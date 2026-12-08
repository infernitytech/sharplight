using System.Globalization;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// A gated attention output <c>Mul(o, Sigmoid(gate))</c> that is the whole of a plain elementwise unit, with o an attention output read only
    /// by the Mul (<see cref="FindAttentionGateGroups"/>, #1480): the output gate of Qwen3.5 / 3.6 / 3.8's gated attention layers
    /// (<c>attn_output_gate</c>), whose product the o projection reads.
    /// </summary>
    private sealed class AttentionGateGroup
    {
        /// <summary>The elementwise unit (Sigmoid, Mul).</summary>
        public required LoweringUnit Unit { get; init; }

        /// <summary>The attention output o.</summary>
        public required Value Output { get; init; }

        /// <summary>The gate (the Sigmoid's input).</summary>
        public required Value Gate { get; init; }

        /// <summary>The product o · sigmoid(gate) (the Mul's output, the unit's only output).</summary>
        public required Value Product { get; init; }

        /// <summary>Set when the attention is lowered: the steps whose prompt attention launch writes the product (its f32 rows or E4M3 rows).</summary>
        public Func<Bindings, bool>? Served { get; set; }

        /// <summary>Set when the attention writes the product's E4M3 rows (<c>FN_F8OUT</c>): the rows, their first step and the steps it writes them.</summary>
        public (TensorRef Copy, long MinRows, Func<Bindings, bool> Writes)? Fp8 { get; set; }
    }

    /// <summary>The gated attention outputs by the attention output they gate (<see cref="FindAttentionGateGroups"/>).</summary>
    private readonly Dictionary<Value, AttentionGateGroup> _attentionGateGroups = [];

    /// <summary>The gated attention outputs by their unit, once the attention writes their product (<see cref="PlanAttentionGate"/>).</summary>
    private readonly Dictionary<LoweringUnit, AttentionGateGroup> _attentionGateUnits = [];

    /// <summary>
    /// Finds the plain elementwise units that are exactly <c>Mul(o, Sigmoid(gate))</c> (either operand order) over one shape, whose o is the
    /// output of an attention node read by the Mul only, whose sigmoid is read by the Mul only and whose product leaves the unit as its only
    /// output (<see cref="AttentionGateGroup"/>, #1480). Whether the attention computes the product is decided when it is lowered
    /// (<see cref="PlanAttentionGate"/>). <see cref="PerformanceOptions.FusedAttentionGate"/> = false (a load, #1966) or <c>SHARPLIGHT_ATTN_GATE=0</c>
    /// (the process) disables it.
    /// </summary>
    private void FindAttentionGateGroups(List<LoweringUnit> units, Dictionary<Value, List<Node>> consumers)
    {
        if (!DiagnosticSwitches.AttentionGate || _opt.Compile.Performance.FusedAttentionGate is false || _opt.Compile.BatchInvariant || !_compiler.CompilesCuda(_opt.Target) || !_opt.Has(DeviceFeatures.NativeAttention))
        {
            return;
        }

        foreach (var unit in units)
        {
            if (!IsPlainElementwiseUnit(unit) || unit.Gathers is not null || unit.Absorbed is not null || unit.SliceHead is not null
                || unit.Fused is not { Count: 2 } group || unit.FusedOutputs is not [var product] || product.Producer is not { Op.Name: "Mul" } mul
                || !group.Contains(mul) || mul.Inputs.Length != 2)
            {
                continue;
            }

            int sigmoidSlot = mul.Inputs[0].Producer is { Op.Name: "Sigmoid" } s0 && group.Contains(s0) ? 0
                : mul.Inputs[1].Producer is { Op.Name: "Sigmoid" } s1 && group.Contains(s1) ? 1 : -1;
            if (sigmoidSlot < 0)
            {
                continue;
            }

            var sigmoid = mul.Inputs[sigmoidSlot].Producer!;
            var o = mul.Inputs[1 - sigmoidSlot];
            var gate = sigmoid.Inputs[0];
            if (o.Producer is not { Op.Name: "CachedAttention" or "Attention" } || o.Type != DataType.F32 || gate.Type != DataType.F32
                || product.Type != DataType.F32 || o.Shape.Rank != 3 || !o.Shape.Equals(product.Shape) || !o.Shape.Equals(gate.Shape)
                || _segmentOutputs.Contains(o) || _segmentOutputs.Contains(sigmoid.Output) || _segmentOutputs.Contains(product)
                || !consumers.TryGetValue(o, out var oReaders) || oReaders is not [var r0] || r0 != mul
                || !consumers.TryGetValue(sigmoid.Output, out var sReaders) || sReaders is not [var r1] || r1 != mul)
            {
                continue;
            }

            _attentionGateGroups[o] = new AttentionGateGroup { Unit = unit, Output = o, Gate = gate, Product = product };
        }
    }

    /// <summary>
    /// The launches of a gated attention output written by the prompt attention (<see cref="PlanAttentionGate"/>): the f32 form (the
    /// product's rows) and the E4M3 form (the fp8 GEMM's rows), each the native variants of the f32 launch at the steps it takes them.
    /// </summary>
    private sealed class AttentionGateStore
    {
        /// <summary>The group the launches serve.</summary>
        public required AttentionGateGroup Group { get; init; }

        /// <summary>The gate's rows as the kernel reads them (the f32 view; a bf16 plane is addressed through it).</summary>
        public required TensorRef Gate { get; init; }

        /// <summary>The product's f32 rows.</summary>
        public required TensorRef Product { get; init; }

        /// <summary>The variants writing the product's f32 rows (<c>FN_GATE</c>).</summary>
        public required List<KernelVariant> RowVariants { get; init; }

        /// <summary>The variants writing the E4M3 rows (<c>FN_GATE</c> + <c>FN_F8OUT</c>), empty without them.</summary>
        public required List<KernelVariant> CodeVariants { get; init; }
    }

    /// <summary>
    /// Plans the output gate of <paramref name="plan"/>'s attention in <c>attn_prefill_native.cu</c>'s epilogue (<c>FN_GATE</c>, #1480): when the
    /// attention output is gated by a <see cref="AttentionGateGroup"/>, the native variants (<paramref name="gateForms"/>, by kernel) multiply their
    /// rows by sigmoid(gate) and store the product's f32 rows themselves, or — when every reader of the product is the fp8 GEMM taking its rows
    /// of HQ · DV values (checked after lowering, <see cref="ReadersUseCopy"/>) — its E4M3 rows (<c>FN_F8OUT</c>, quantize_fp8's arithmetic,
    /// registered as the product's <see cref="_fp8Copies"/>), at the steps whose launch selects a native variant first while no other launch writes
    /// rows of the output (<paramref name="otherWriters"/>: the mixed step's decode launch). The gate's <c>fused[Sigmoid,Mul]</c> launch then
    /// runs at the other steps only (<see cref="AttentionGateServed"/>), followed by a quantize_fp8 of its rows where the E4M3 rows are read but
    /// not written by the attention (<see cref="EmitAttentionGateCodes"/>). Before, the attention stored f32 rows and the gate launch read them
    /// with the gate rows (~70 µs per Qwen3.8-27B-FP8 layer at 2,048 rows). Off for batch-invariant loads and under a launch condition.
    /// Returns the f32 launch's variants (none selected at the gated steps) and the store, or the variants unchanged and null.
    /// </summary>
    private (List<KernelVariant> Variants, AttentionGateStore? Store) PlanAttentionGate(AttentionPlan plan, List<KernelVariant> variants,
        Dictionary<CompiledKernel, Func<IReadOnlyDictionary<string, string>, KernelVariant>> gateForms, Func<Bindings, bool>? otherWriters)
    {
        var q = plan.Q;
        if (!_attentionGateGroups.TryGetValue(plan.Node.Output, out var group) || gateForms.Count == 0 || _launchCondition is not null
            || _opt.MatMulInputStatistics is not null || !variants.Any(v => gateForms.ContainsKey(v.Kernel)))
        {
            return (variants, null);
        }

        long rowsMax = q.Symbol is null ? q.Shape[0] : Bound(Dim.Sym(q.Symbol));
        var o = plan.Output;
        var g = Ref(group.Gate);
        var product = Produce(group.Product);
        long[] shape = [rowsMax, plan.HQ, plan.DV];
        bool Rows3(TensorRef r) => r.Rank == 3 && r.Shape.SequenceEqual(shape) && r.Symbol == q.Symbol && r.Type == DataType.F32;
        if (!Rows3(o) || !Rows3(g) || !Rows3(product) || !product.IsDense || g.Strides[2] != 1 || g.Strides[0] % 2 != 0 || g.Strides[1] % 2 != 0
            || g.ByteOffset % 8 != 0)
        {
            return (variants, null);
        }

        var macros = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["FN_GATE"] = "1",
            ["GS0"] = g.Strides[0].ToString(CultureInfo.InvariantCulture) + "ull",
            ["GS1"] = g.Strides[1].ToString(CultureInfo.InvariantCulture) + "ull",
        };
        if (_bf16Planes.TryGetValue(RootOf(group.Gate), out var plane) && plane.Readers is not null)
        {
            // The q projection stores its rows as a bf16 plane from plane.MinRows step rows on (#1373): read its words there.
            long shift = (g.ByteOffset - plane.Ref.ByteOffset) / 4;
            if (g.Buffer != plane.Ref.Buffer || g.ByteOffset < plane.Ref.ByteOffset || (g.ByteOffset - plane.Ref.ByteOffset) % 8 != 0)
            {
                return (variants, null);
            }

            macros["G16_MIN"] = plane.MinRows.ToString(CultureInfo.InvariantCulture) + "u";
            macros["G16_SHIFT"] = shift.ToString(CultureInfo.InvariantCulture);
        }

        // Readers taking another prefill copy (the f16 copy of 16-bit GEMMs): #1148's row form of the gate launch writes it (and its range
        // fixup); the f32 form here would leave the conversion to the GEMM, which costs what the fold saves (RTX 5090, Qwen3.5-0.8B bf16:
        // 182.4 vs 182.5 µs per layer).
        var copyCode = PrefillCopyCode(group.Product, plan.DV, throughReshapes: true);
        if (copyCode is { Code: not ActivationCode.Fp8 })
        {
            return (variants, null);
        }

        // The E4M3 rows of the fp8 GEMM reading the product as rows of HQ · DV values (as AddFp8CopyOutput allocates them for a norm).
        long k = plan.HQ * plan.DV;
        long codesMin = NormCopyPrefillMinRows;
        TensorRef? copy = null;
        if (DiagnosticSwitches.AttentionGateFp8 && k % 128 == 0 && plan.DV / (Math.Max(plan.D, plan.DV) > 256 ? 2 : 1) % 128 == 0
            && _opt.Has(DeviceFeatures.SubgroupOps) && _opt.SubgroupSize == 32 && codesMin <= rowsMax && RootOf(group.Product) == group.Product
            && product.Buffer == _arena && !_fp8Copies.ContainsKey(group.Product)
            && copyCode is { Code: ActivationCode.Fp8, ReaderK: var readerK } && readerK == k)
        {
            long allocatedRows = Fp8ActivationRows(rowsMax, k + k / 32);
            var allocation = new object();
            long offset = _alloc.Allocate(allocation, allocatedRows * (k + k / 32));
            if (!_rootScratch.TryGetValue(group.Product, out var list))
            {
                _rootScratch[group.Product] = list = [];
            }

            list.Add(allocation);
            long[] copyShape = [allocatedRows, k + k / 32];
            copy = new TensorRef(_arena, offset, DataType.U8, copyShape, TensorRef.DenseStrides(copyShape), q.Symbol);
            NoteDenseScales(copy, rowsMax);
            _fp8Copies[group.Product] = (copy, r => r >= codesMin);
        }

        bool codesOnly = false;
        if (copy is not null)
        {
            _deferredCopyChecks.Add(() => codesOnly = ReadersUseCopy(group.Product, codesMin, rowsMax));
        }

        KernelVariant[] original = [.. variants];
        bool Native(Bindings b)
        {
            if (otherWriters is not null && otherWriters(b))
            {
                return false;
            }

            foreach (var v in original)
            {
                if (v.When(b))
                {
                    return gateForms.ContainsKey(v.Kernel);
                }
            }

            return false;
        }

        bool Codes(Bindings b) => codesOnly && Rows(b, q) >= codesMin && Native(b);
        bool RowsForm(Bindings b) => !Codes(b) && Native(b);
        var nativeOriginal = original.Where(v => gateForms.ContainsKey(v.Kernel)).ToArray();
        var rowVariants = nativeOriginal.Select(v => gateForms[v.Kernel](macros) with { When = b => v.When(b) && RowsForm(b) }).ToList();
        var codeVariants = new List<KernelVariant>();
        if (copy is not null)
        {
            var codeMacros = new Dictionary<string, string>(macros, StringComparer.Ordinal) { ["FN_F8OUT"] = "1" };
            if (DenseScaleCapacityOf(copy) is > 0 and var cap)
            {
                codeMacros["F8_XCAP"] = cap.ToString(CultureInfo.InvariantCulture);
            }

            if (Fp8BlockScaled)
            {
                codeMacros["E4M3_UE8M0"] = "1";
            }

            codeVariants = [.. nativeOriginal.Select(v => gateForms[v.Kernel](codeMacros) with { When = b => v.When(b) && Codes(b) })];
            group.Fp8 = (copy, codesMin, Codes);
        }

        group.Served = Native;
        _attentionGateUnits[group.Unit] = group;
        var store = new AttentionGateStore { Group = group, Gate = g, Product = product, RowVariants = rowVariants, CodeVariants = codeVariants };
        return ([.. original.Select(v => v with { When = b => v.When(b) && !Native(b) })], store);
    }

    /// <summary>Emits the launches of <paramref name="store"/> after the attention's f32 launch (its arguments, see <see cref="EmitAttentionLaunch"/>).</summary>
    private void EmitAttentionGate(AttentionPlan plan, AttentionGateStore store, TensorRef part, bool split, TensorRef? arrivals)
    {
        EmitAttentionLaunch(plan, store.RowVariants, part, 0, split, arrivals, gate: (store.Gate, store.Product));
        if (store.Group.Fp8 is { } fp8 && store.CodeVariants.Count > 0)
        {
            EmitAttentionLaunch(plan, store.CodeVariants, part, 0, split, arrivals, gate: (store.Gate, fp8.Copy));
        }
    }

    /// <summary>
    /// The steps at which the gate group of <paramref name="unit"/> need not run because the attention wrote its product
    /// (<see cref="PlanAttentionGate"/>), or null for other units.
    /// </summary>
    private AttentionGateGroup? AttentionGateServed(LoweringUnit unit) => _attentionGateUnits.Remove(unit, out var group) ? group : null;

    /// <summary>
    /// After the gate group of <paramref name="group"/> (lowered for the steps the attention does not serve): quantize_fp8 of its f32 rows into
    /// the product's E4M3 rows at the steps from their first one on where the attention did not write them (the fp8 GEMM converts smaller
    /// steps itself, <see cref="NormFp8Copy"/>).
    /// </summary>
    private void EmitAttentionGateCodes(AttentionGateGroup group)
    {
        if (group.Fp8 is not { } fp8)
        {
            return;
        }

        var product = Ref(group.Product);
        long k = product.Shape[1] * product.Shape[2];
        var writes = fp8.Writes;
        long min = fp8.MinRows;
        Emit($"{group.Product.Name} x→fp8", [group.Product.Producer!],
            [new KernelVariant(b => Rows(b, product) >= min && !writes(b), Lib("gemm_fp8.slang", "quantize_fp8", QuantizeFp8Macros(k, k, fp8.Copy)),
                b => new Grid(Grid.Div(Rows(b, product) * (k / 4), 256)))],
            [Pointer(product), Pointer(fp8.Copy), TokenArg(product)], [product], [fp8.Copy]);
    }
}
