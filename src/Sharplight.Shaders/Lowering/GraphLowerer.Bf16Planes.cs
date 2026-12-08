using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>The fused elementwise units that compute a row norm of their input in the same kernel, by norm node (<see cref="LoweringUnit.NormHead"/>).</summary>
    private readonly Dictionary<Node, LoweringUnit> _normHeadUnits = [];

    /// <summary>
    /// f32 values whose writers store them as bf16 (element e as the 16-bit word e of the value's bytes) for steps of <c>MinRows</c>
    /// rows or more (#1229), with the tensor they were written as, its rows per step row, and whether the reading row norm loads them so
    /// (<see cref="Bf16NormInputs"/>). Checked after lowering: a plane nobody reads as bf16 is a planning error.
    /// </summary>
    private readonly Dictionary<Value, Bf16Plane> _bf16Planes = [];

    /// <summary>A value stored as bf16 at prefill sizes (see <see cref="_bf16Planes"/>).</summary>
    private sealed class Bf16Plane
    {
        public required TensorRef Ref { get; init; }

        public required long MinRows { get; init; }

        public bool Read { get; set; }

        /// <summary>
        /// The matmul writing the plane when its launches are checked (#1247, <see cref="GuardBf16Writers"/>): every launch of it that writes
        /// the plane must run a kernel of <see cref="_bf16StoreKernels"/> at steps of <see cref="MinRows"/> rows or more; null for writers
        /// whose kernels key the store on the rows themselves (the gated delta rule).
        /// </summary>
        public Node? Writer { get; init; }

        /// <summary>The writer's step rows (with <see cref="Writer"/>).</summary>
        public Func<Bindings, long>? Rows { get; init; }

        /// <summary>
        /// The reading nodes that have yet to load the plane as bf16, when every one of them must (#1373, <see cref="AttentionInputBf16Readers"/>):
        /// each removes itself when it does; any left over after lowering is a planning error.
        /// </summary>
        public HashSet<Node>? Readers { get; init; }
    }

    /// <summary>Kernels that store their output as bf16 from the step rows of the plane they write (<see cref="Bf16Plane.MinRows"/>, #1247).</summary>
    private readonly HashSet<CompiledKernel> _bf16StoreKernels = [];

    /// <summary>Notes the units with a head norm (called once the units are formed).</summary>
    private void IndexNormHeadUnits(List<LoweringUnit> units)
    {
        foreach (var unit in units)
        {
            if (unit.NormHead is { } norm)
            {
                _normHeadUnits[norm] = unit;
            }

            foreach (var node in unit.Fused ?? [])
            {
                _fusedUnitOf[node] = unit;
            }
        }
    }

    /// <summary>
    /// The first step (in rows) from which gated delta rule <paramref name="delta"/> stores its output <paramref name="o"/> as bf16
    /// (#1229; 0: never): when the output's only reader is a row norm fused at the head of an elementwise group (the gated output norm
    /// <c>RmsNorm+fused[Silu,Mul]</c>), and the group's output is read only by fp8 GEMMs, so that the norm writes their E4M3 rows (3
    /// mantissa bits; bf16 inputs move single codes at rounding boundaries) from <see cref="NormCopyPrefillMinRows"/> rows on. Every
    /// writer of the output (the chunked state passes and the token-by-token kernel of short runs) then stores bf16 from that step on
    /// (<c>O16_MIN</c>), and the norm loads it so (<see cref="Bf16NormInputs"/>). Under every matrix precision: the reader is the E4M3
    /// copy anyway. <c>SHARPLIGHT_DELTA_OUT_BF16=0</c> disables it. With <c>=1</c> (opt-in, #1558) also when the group's output is read only
    /// by f16 GEMMs (bf16 models; <see cref="NormGroupTakesBf16"/>: under <see cref="MatrixPrecision.Reduced"/>, <c>SHARPLIGHT_NORM_GATE_BF16</c>
    /// overrides), on every provider with the bf16 store (CUDA's state passes, state16.slang on Vulkan / Metal): it saved no step time on
    /// the RTX 4090 (CUDA and Vulkan, Qwen3.5-0.8B bf16) and raised the KL to Full by ~6 %.
    /// </summary>
    private long DeltaOutputBf16MinRows(Node delta, TensorRef o)
    {
        var y = delta.Output;
        // Batch-invariant serving (#1472): no bf16 store that only steps from NormCopyPrefillMinRows rows take.
        if (DiagnosticSwitches.DeltaOutputBf16 is false || !DiagnosticSwitches.NormGroupedCopy || _opt.Compile.BatchInvariant || !_opt.Has(DeviceFeatures.SubgroupOps) || _opt.SubgroupSize != 32
            || o.Type != DataType.F32 || !o.IsDense || o.Buffer != _arena || o.Rank != 3 || _segmentOutputs.Contains(y) || _opt.MatMulInputStatistics is not null)
        {
            return 0;
        }

        Node? reader = null;
        foreach (var node in _seg.Nodes)
        {
            foreach (var input in node.Inputs)
            {
                if (RootOf(input) != y)
                {
                    continue;
                }

                // One reader, of the value itself (no views).
                if (reader is not null || input != y)
                {
                    return 0;
                }

                reader = node;
            }
        }

        if (reader is not { Op.Name: "RmsNorm" } norm || norm.Inputs[0] != y || !_normHeadUnits.TryGetValue(norm, out var unit)
            || unit.FusedOutputs is not [var gated] || gated.Type != DataType.F32 || unit.ExpertSum is not null)
        {
            return 0;
        }

        if (DiagnosticSwitches.DeltaOutputBf16 is true ? !NormGroupTakesBf16(gated, o.Shape[2]) : !NormGroupWritesFp8(gated, o.Shape[2]))
        {
            return 0;
        }

        long minRows = NormCopyPrefillMinRows;
        _bf16Planes[y] = new Bf16Plane { Ref = o, MinRows = minRows };
        return minRows;
    }

    /// <summary>
    /// True when the norm group's output <paramref name="gated"/> (rows of <paramref name="k"/> values) is written as the E4M3 rows of fp8
    /// GEMMs: its rows read directly, or several of them as one reader row through reshapes (AddFp8CopyOutput).
    /// </summary>
    private bool NormGroupWritesFp8(Value gated, long k)
        => k % 128 == 0
           && (PrefillCopyCode(gated, k)?.Code == ActivationCode.Fp8
               || (PrefillCopyCode(gated, k, throughReshapes: true) is { Code: ActivationCode.Fp8 } grouped && grouped.ReaderK % 128 == 0));

    /// <summary>
    /// True when the z gate of norm group output <paramref name="gated"/> (rows of <paramref name="k"/> values) may be bf16: the group's
    /// output is written as the E4M3 rows of fp8 GEMMs (<see cref="NormGroupWritesFp8"/>, every precision), or (#1301) read only by f16
    /// tensor-core GEMMs (an f16 copy: 10 mantissa bits, so a bf16 z is a real precision drop before the Silu) under
    /// <see cref="MatrixPrecision.Reduced"/>, or under every precision with <c>SHARPLIGHT_NORM_GATE_BF16=1</c> (<c>=0</c> never).
    /// </summary>
    private bool NormGroupTakesBf16(Value gated, long k)
        => NormGroupWritesFp8(gated, k)
           || ((DiagnosticSwitches.NormGateBf16 ?? _opt.Compile.AllowReducedPrecision)
               && (PrefillCopyCode(gated, k)?.Code == ActivationCode.F16
                   || (DiagnosticSwitches.NormGroupedCopy && PrefillCopyCode(gated, k, throughReshapes: true)?.Code == ActivationCode.F16)));

    /// <summary>
    /// The first step (in rows) from which weight matmul <paramref name="p"/> stores its output as bf16 (#1247; 0: never), when its writers
    /// from <paramref name="storeMin"/> rows on can (the caller's kernels, which it then adds to <see cref="_bf16StoreKernels"/>): when the
    /// output's only reader is a reshape (a dense view of it) whose readers all lie in the elementwise group of a row norm fused at the
    /// group's head (the gated DeltaNet layer's z gate, read by the Silu / Sigmoid of <c>RmsNorm+fused[Silu,Mul]</c>), and the group's
    /// output is read only by fp8 GEMMs, so that the norm writes their E4M3 rows (as <see cref="DeltaOutputBf16MinRows"/>), from
    /// <see cref="NormCopyPrefillMinRows"/> rows on. The norm loads it so (<see cref="Bf16NormInputs"/>); every other launch of the matmul
    /// that writes the output is checked not to run at those steps (<see cref="GuardBf16Writers"/>). Also (#1305, under
    /// <see cref="MatrixPrecision.Reduced"/>) when the output's only reader is a causal conv1d reading it as its input x (the gated DeltaNet
    /// layer's q / k / v in-projection), from <paramref name="storeMin"/> rows on: every conv kernel loads it so (<see cref="ConvInputBf16"/>).
    /// Also (#1373, CUDA, under <see cref="MatrixPrecision.Reduced"/> by default) when an attention layer's merged q / k norm + rope + cache
    /// write and plain elementwise groups are its only readers (a gated attention layer's q / k / v projections), from
    /// <paramref name="storeMin"/> rows on (<see cref="AttentionInputBf16Readers"/>).
    /// The conv input and the attention inputs also outside Reduced (except under <see cref="MatrixPrecision.Full"/>) when the writer is the
    /// hand-written FP8 GEMM (<paramref name="fp8"/>, #1914, <see cref="Fp8OutputBf16Allowed"/>). The FP4 GEMM (<paramref name="fp4"/>, #1963)
    /// plans only the attention inputs, by the same precision rule (<see cref="Fp4OutputBf16Allowed"/>).
    /// <c>SHARPLIGHT_GEMM_OUT_BF16=0</c> disables all three, <c>SHARPLIGHT_CONV_IN_BF16=0</c> the conv input, <c>SHARPLIGHT_QKV_OUT_BF16=0</c> the
    /// attention inputs.
    /// The hand-written f16 GEMM of bf16 models plans all three too (#1301: the z gate, whose norm group may then also feed f16 GEMMs under
    /// <see cref="MatrixPrecision.Reduced"/>, <see cref="NormGroupTakesBf16"/>; #1558: the conv input and the attention inputs, both
    /// Reduced-only by their own rules), including its bias epilogue (<paramref name="bias"/>: the launch writes the Add's output
    /// <paramref name="biasOutput"/>, the q / k / v biases of Qwen2 / gpt-oss).
    /// </summary>
    private long GemmOutputBf16MinRows(MatMulPlan p, long storeMin, MatMulEpilogue? bias = null, TensorRef? biasOutput = null, bool fp8 = false,
        bool fp4 = false)
    {
        // #1558: with a bias epilogue the launch writes the Add's output (biasOutput, dense rows of the matmul's width).
        var y = bias?.Output ?? p.Node.Output;
        var yRef = biasOutput ?? p.Y;
        // Batch-invariant serving (#1472): a bf16 store from storeMin rows rounds those steps' outputs, not the smaller steps'.
        if (!DiagnosticSwitches.GemmOutputBf16 || (_opt.Compile.BatchInvariant && storeMin > 1) || !_opt.Has(DeviceFeatures.SubgroupOps) || _opt.SubgroupSize != 32
            || (bias is null) != (biasOutput is null)
            || yRef.Type != DataType.F32 || !yRef.IsDense || yRef.Buffer != _arena || p.RowsPerLead != 1 || yRef.Rank != 2 || yRef.Shape[1] != p.N
            || _segmentOutputs.Contains(y) || _columnSlices.Contains(y) || _opt.MatMulInputStatistics is not null || _bf16Planes.ContainsKey(y)
            || (bias is null && p.Macros.GetValueOrDefault("Y_STRIDE") != p.N.ToString(System.Globalization.CultureInfo.InvariantCulture))
            || !_refs.TryGetValue(y, out var stored) || stored.Buffer != yRef.Buffer || stored.ByteOffset != yRef.ByteOffset)
        {
            return 0;
        }

        // The conv input of a causal conv1d (#1305): from the rows the caller's kernels store bf16 on, read by every conv kernel.
        if (!fp4 && ConvInputReader(y, fp8) is { } conv)
        {
            if (storeMin > p.X.Shape[0] * p.RowsPerLead)
            {
                return 0;
            }

            _bf16Planes[y] = new Bf16Plane { Ref = yRef, MinRows = storeMin, Writer = p.Node, Rows = p.RowCount };
            _convInputPlanes[conv] = y;
            return storeMin;
        }

        // An attention layer's q / k / v (#1373): from the rows the caller's kernels store bf16 on, read by its rope_qkv launch and plain
        // elementwise groups (the output gate).
        if (AttentionInputBf16Readers(y, fp8, fp4) is { } attentionReaders)
        {
            if (storeMin > p.X.Shape[0] * p.RowsPerLead)
            {
                return 0;
            }

            _bf16Planes[y] = new Bf16Plane { Ref = yRef, MinRows = storeMin, Writer = p.Node, Rows = p.RowCount, Readers = attentionReaders };
            return storeMin;
        }

        if (fp4 || !DiagnosticSwitches.NormGroupedCopy)
        {
            return 0;
        }

        // One reshape of the value itself; every reader of the reshape inside one norm group.
        Node? view = null;
        var readers = new List<Node>();
        foreach (var node in _seg.Nodes)
        {
            foreach (var input in node.Inputs)
            {
                if (RootOf(input) != y)
                {
                    continue;
                }

                if (input == y)
                {
                    if (view is not null || node.Op.Name != "Reshape" || node.Op.Category != OpCategory.View || _segmentOutputs.Contains(node.Output))
                    {
                        return 0;
                    }

                    view = node;
                }
                else if (view is null || input != view.Output)
                {
                    return 0;
                }
                else
                {
                    readers.Add(node);
                }
            }
        }

        if (view is null || readers.Count == 0
            || _normHeadUnits.Values.FirstOrDefault(u => u.Fused is { } f && readers.All(f.Contains)) is not { } unit
            || unit.FusedOutputs is not [var gated] || gated.Type != DataType.F32 || unit.ExpertSum is not null
            || view.Output.Shape.Rank < 2 || view.Output.Shape[view.Output.Shape.Rank - 1].IsSymbolic
            || !NormGroupTakesBf16(gated, view.Output.Shape[view.Output.Shape.Rank - 1].Fixed))
        {
            return 0;
        }

        long minRows = Math.Max(NormCopyPrefillMinRows, storeMin);
        if (minRows > p.X.Shape[0] * p.RowsPerLead)
        {
            return 0;
        }

        _bf16Planes[y] = new Bf16Plane { Ref = yRef, MinRows = minRows, Writer = p.Node, Rows = p.RowCount };
        return minRows;
    }

    /// <summary>
    /// True when the outputs of a hand-written FP8 GEMM (<paramref name="fp8"/>) that only an attention layer's q / k / v readers or a causal
    /// conv1d read may be bf16 planes under the compile's precision although it is not <see cref="MatrixPrecision.Reduced"/> (#1914,
    /// <see cref="DiagnosticSwitches.Fp8OutputBf16"/>): its products read E4M3 activations and weights, so the output's bf16 rounding is
    /// small against their own error (vLLM's FP8 GEMMs write bf16). Not under <see cref="MatrixPrecision.Full"/>, the reference setting.
    /// </summary>
    private bool Fp8OutputBf16Allowed(bool fp8)
        => fp8 && DiagnosticSwitches.Fp8OutputBf16 && _opt.Compile.MatrixPrecision != MatrixPrecision.Full;

    /// <summary>
    /// True when the outputs of the FP4 GEMM (<paramref name="fp4"/>) that only an attention layer's q / k / v readers read may be bf16 planes under
    /// the compile's precision although it is not <see cref="MatrixPrecision.Reduced"/> (#1963, <see cref="DiagnosticSwitches.Fp4OutputBf16"/>): the
    /// rule of <see cref="Fp8OutputBf16Allowed"/> — its products read E2M1 activations and weights, so the output's bf16 rounding is small against
    /// their own error (vLLM's FP4 GEMMs write bf16). Not under <see cref="MatrixPrecision.Full"/>.
    /// </summary>
    private bool Fp4OutputBf16Allowed(bool fp4)
        => fp4 && DiagnosticSwitches.Fp4OutputBf16 && _opt.Compile.MatrixPrecision != MatrixPrecision.Full;

    /// <summary>
    /// Whether the outputs of a weight matmul (a hand-written FP8 GEMM when <paramref name="fp8"/>, the FP4 GEMM when <paramref name="fp4"/>) that only
    /// an attention layer's q / k / v readers or a causal conv1d read may be bf16 planes: as <see cref="PerformanceOptions.Bf16ProjectionOutputs"/> forces
    /// for the load (#1966), else under <see cref="MatrixPrecision.Reduced"/> or where <see cref="Fp8OutputBf16Allowed"/> / <see cref="Fp4OutputBf16Allowed"/>.
    /// </summary>
    private bool ProjectionOutputsBf16(bool fp8, bool fp4 = false)
        => _opt.Compile.Performance.Bf16ProjectionOutputs ?? (_opt.Compile.AllowReducedPrecision || Fp8OutputBf16Allowed(fp8) || Fp4OutputBf16Allowed(fp4));

    /// <summary>
    /// <paramref name="variants"/> of a launch of <paramref name="nodes"/> writing <paramref name="writes"/>: where it writes a plane whose
    /// matmul writer is checked (<see cref="Bf16Plane.Writer"/>), the variants whose kernels do not store bf16 throw when they would run at
    /// a step from the plane's rows on (a lowering error: the norm would read f32 bytes as bf16).
    /// </summary>
    private IReadOnlyList<KernelVariant> GuardBf16Writers(Node[] nodes, IReadOnlyList<KernelVariant> variants, BufferRange[] writes)
    {
        foreach (var (value, plane) in _bf16Planes)
        {
            if (plane is not { Writer: { } writer, Rows: { } rows } || !nodes.Contains(writer) || !writes.Any(w => w.Overlaps(Range(plane.Ref))))
            {
                continue;
            }

            long minRows = plane.MinRows;
            variants = [.. variants.Select(v => _bf16StoreKernels.Contains(v.Kernel) ? v : v with
            {
                When = b => v.When(b) && (rows(b) < minRows
                    ? true
                    : throw new InvalidOperationException($"{value.Name}: a launch storing f32 runs at {rows(b)} rows, where the norm reads bf16 (from {minRows})."))
            })];
        }

        return variants;
    }

    /// <summary>
    /// The inputs (by index, <paramref name="inputIndex"/>) of a row norm launch over <paramref name="shape"/> that hold a bf16 plane at
    /// prefill sizes (<see cref="_bf16Planes"/>), with the norm row count from which they do; marks those planes read.
    /// </summary>
    private Dictionary<int, long> Bf16NormInputs(Dictionary<Value, int> inputIndex, List<TensorRef> inputs, long[] shape)
    {
        var found = new Dictionary<int, long>();
        if (_bf16Planes.Count == 0 || shape.Length == 0 || shape[^1] == 0)
        {
            return found;
        }

        foreach (var (value, i) in inputIndex)
        {
            // The plane itself, or a view of it (a reshape: same bytes, dense, as many elements per step row).
            if (!_bf16Planes.TryGetValue(value, out var plane) && !_bf16Planes.TryGetValue(RootOf(value), out plane))
            {
                continue;
            }

            var input = inputs[i];
            var r = plane.Ref;
            if (input.Buffer != r.Buffer || input.ByteOffset != r.ByteOffset || input.Type != DataType.F32 || !input.IsDense || !r.IsDense
                || input.Symbol != r.Symbol || !input.Shape.SequenceEqual(shape) || r.Shape[0] != shape[0]
                || r.Shape.Aggregate(1L, (a, d) => a * d) != shape.Aggregate(1L, (a, d) => a * d))
            {
                continue;
            }

            // p.rows counts norm rows: a step row of the plane's writer holds Shape[1..] values.
            long perStepRow = r.Shape.Skip(1).Aggregate(1L, (a, d) => a * d) / shape[^1];
            found[i] = plane.MinRows * perStepRow;
            plane.Read = true;
        }

        return found;
    }

    /// <summary>Throws when a value was stored as bf16 but no reader loaded it so (a planning error: the reader would see garbage).</summary>
    private void CheckBf16Planes()
    {
        foreach (var (value, plane) in _bf16Planes)
        {
            if (!plane.Read)
            {
                throw new InvalidOperationException($"{value.Name}: its writer stores bf16 at prefill sizes, but no reader loads it so.");
            }

            if (plane.Readers is { Count: > 0 } left)
            {
                throw new InvalidOperationException($"{value.Name}: its writer stores bf16 at prefill sizes, but {string.Join(", ", left.Select(n => n.Output.Name))} read it as f32.");
            }
        }
    }
}
