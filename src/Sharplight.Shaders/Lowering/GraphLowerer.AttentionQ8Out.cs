using System.Globalization;
using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// A static quantization <c>Clip(Round(o / s))</c> of an attention output o (through reshapes) that is the whole of a plain elementwise
    /// unit (<see cref="FindAttentionCodeGroups"/>, #1715): a QDQ encoder's attention-output codes, which the o projection's int8 GEMM reads.
    /// </summary>
    private sealed class AttentionCodeGroup
    {
        /// <summary>The elementwise unit computing the codes (Div, Round, Clip).</summary>
        public required LoweringUnit Unit { get; init; }

        /// <summary>The Div node (its first input is o or a reshape of it).</summary>
        public required Node Div { get; init; }

        /// <summary>The codes (the Clip's output, the unit's only output).</summary>
        public required Value Codes { get; init; }

        /// <summary>The scale s (the Div's one-element constant divisor).</summary>
        public required float Scale { get; init; }

        /// <summary>The Clip's lower bound.</summary>
        public required float Lo { get; init; }

        /// <summary>The Clip's upper bound.</summary>
        public required float Hi { get; init; }

        /// <summary>True when the Div is the only reader of o (through reshapes) and o is no segment output.</summary>
        public required bool OnlyReader { get; init; }

        /// <summary>Set after lowering: every reader of the codes takes the attention-written q8_1 rows where they are written.</summary>
        public bool ReadersTakeRows { get; set; }

        /// <summary>Set when the unit is lowered: the Div reads o's own rows (the reshapes between them are views).</summary>
        public bool ReadsRoot { get; set; }

        /// <summary>The attention output o.</summary>
        public required Value Output { get; init; }

        /// <summary>Set when the attention is lowered: the steps whose <c>O_Q8</c> launch writes the codes' q8_1 rows.</summary>
        public Func<Bindings, bool>? Stores { get; set; }
    }

    /// <summary>The attention-output code groups by the attention output they quantize (<see cref="FindAttentionCodeGroups"/>).</summary>
    private readonly Dictionary<Value, AttentionCodeGroup> _attentionCodeGroups = [];

    /// <summary>The attention-output code groups by their unit, once the attention writes their codes (<see cref="PlanAttentionQ8Output"/>).</summary>
    private readonly Dictionary<LoweringUnit, AttentionCodeGroup> _attentionCodeUnits = [];

    /// <summary>
    /// Finds the plain elementwise units that are exactly <c>Clip(Round(x / s))</c> with int8 bounds (<see cref="QuantizedProducts.IsInt8"/>)
    /// and a one-element constant s, whose x is the output of an attention node (directly or through reshapes) and whose codes leave the
    /// unit as its only output (<see cref="AttentionCodeGroup"/>, #1715). Whether the attention writes the codes is decided when it is lowered
    /// (<see cref="PlanAttentionQ8Output"/>).
    /// </summary>
    private void FindAttentionCodeGroups(List<LoweringUnit> units, Dictionary<Value, List<Node>> consumers)
    {
        if (!DiagnosticSwitches.AttentionQ8Output || !DiagnosticSwitches.IntegerQ8Copy)
        {
            return;
        }

        foreach (var unit in units)
        {
            if (!IsPlainElementwiseUnit(unit) || unit.Gathers is not null || unit.Absorbed is not null || unit.SliceHead is not null
                || unit.Fused is not { Count: 3 } group || unit.FusedOutputs is not [var codes] || codes.Producer is not { Op.Name: "Clip" } clip
                || !group.Contains(clip) || !QuantizedProducts.IsInt8(codes)
                || clip.Inputs[0].Producer is not { Op.Name: "Round" } round || !group.Contains(round)
                || round.Inputs[0].Producer is not { Op.Name: "Div" } div || !group.Contains(div)
                || PatternValues.ScalarOperand(div, out int other) is not { } scale || other != 0 || !(scale > 0) || !double.IsFinite(scale)
                || !consumers.TryGetValue(div.Output, out var divReaders) || divReaders is not [var r] || r != round
                || !consumers.TryGetValue(round.Output, out var roundReaders) || roundReaders is not [var c] || c != clip
                || _segmentOutputs.Contains(div.Output) || _segmentOutputs.Contains(round.Output))
            {
                continue;
            }

            // Up through reshapes to the attention output; o is read only by that chain when every link has one reader.
            var x = div.Inputs[0];
            bool only = true;
            for (int depth = 0; depth < 4 && x.Producer is { Op.Name: "Reshape" } reshape && reshape.Inputs.Length >= 1; depth++)
            {
                only &= !_segmentOutputs.Contains(x) && consumers.TryGetValue(x, out var xr) && xr.Count == 1;
                x = reshape.Inputs[0];
            }

            if (x.Producer is not { } attention || attention.Op.Name != "Attention" || x.Type != DataType.F32)
            {
                continue;
            }

            only &= !_segmentOutputs.Contains(x) && consumers.TryGetValue(x, out var or) && or.Count == 1;
            _attentionCodeGroups[x] = new AttentionCodeGroup
            {
                Unit = unit,
                Div = div,
                Output = x,
                Codes = codes,
                Scale = (float)scale,
                Lo = clip.Attributes.Get("min", float.NegativeInfinity),
                Hi = clip.Attributes.Get("max", float.PositiveInfinity),
                OnlyReader = only,
            };
        }
    }

    /// <summary>
    /// Plans the int8 codes of <paramref name="plan"/>'s attention output from <c>fe</c>'s epilogue (<c>O_Q8</c> in attention.slang, #1715):
    /// before, <c>fe</c> stored f32 rows and a <c>fused[Div,Round,Clip]</c> launch (<see cref="AttentionCodeGroup"/>) wrote the codes' f32 rows
    /// and the integer q8_1 rows of the o projection's int8 GEMM (#1702, <see cref="AddIntegerQ8CopyOutput"/>). With the same forms of the
    /// attention as <see cref="PlanAttentionSplitOutput"/> (bidirectional <c>fe</c> on the register softmax without key ranges, DV a multiple
    /// of 32), the rows are registered as the codes' producer-written q8_1 rows in the integer form (<see cref="_integerQ8Copies"/>), written
    /// by an <c>O_Q8</c> launch at the steps where <c>fe</c> runs and the int8 GEMMs do (<see cref="Int8GemmMinRows"/>). The codes' group
    /// runs only at the other steps, or at every step when a reader of the codes takes their f32 rows (decided after lowering,
    /// <see cref="ReadersUseCopy"/>); where it does not run and the Div is the only reader of the f32 output, the epilogue skips those rows
    /// (<c>O_Q8</c> 2). Returns the f32 launch's variants (none selected at the steps of the <c>O_Q8</c> launch) and the store, or the
    /// variants unchanged and null. With key ranges (<paramref name="keySplits"/> &gt; 1, fixed ranges without sinks; #1741) <c>fe</c> keeps
    /// writing partials and the store's variants are <c>combine</c> forms (<see cref="AttentionSplitStore.InCombine"/>, emitted by
    /// <see cref="EmitFlashCombine"/>) that write the codes from the merged rows; the returned variants are then unchanged.
    /// <c>SHARPLIGHT_ATTN_Q8_OUT=0</c> or <c>SHARPLIGHT_INTEGER_Q8_COPY=0</c> disable it.
    /// </summary>
    private (List<KernelVariant> Variants, AttentionSplitStore? Store) PlanAttentionQ8Output(AttentionPlan plan, List<KernelVariant> variants,
        KernelVariant? flash, int keySplits)
    {
        var value = plan.Node.Output;
        var o = plan.Output;
        var q = plan.Q;
        long k = plan.HQ * plan.DV;
        if (!_attentionCodeGroups.TryGetValue(value, out var group) || flash is null || (keySplits != 1 && (CausalKeyRanges(plan) > 1 || plan.Sinks is not null))
            || plan.Runs is not null
            || _launchCondition is not null || _opt.MatMulInputStatistics is not null || _opt.SubgroupSize != 32 || !EncoderFlash(plan)
            || CausalFlash(plan) || !RegisterSoftmax(plan) || FeDimensionSplit(plan) != 1 || plan.DV % 32 != 0 || plan.Cross
            || !(_compiler.CompilesCuda(_opt.Target) || _opt.Has(DeviceFeatures.MatrixMmaLayout)) || !_opt.Has(DeviceFeatures.SubgroupOps)
            || value.Type != DataType.F32 || o.Type != DataType.F32 || !o.IsDense || o.Buffer != _arena || o.Rank != 3 || o.Shape[1] * o.Shape[2] != k
            || RootOf(value) != value || _splitCopies.ContainsKey(value))
        {
            return (variants, null);
        }

        var codes = group.Codes;
        var codesShape = codes.Shape;
        if (codesShape.Rank < 2 || codesShape[codesShape.Rank - 1].IsSymbolic || codesShape[codesShape.Rank - 1].Fixed != k || RootOf(codes) != codes
            || Int8GemmMinRows(codes, k) is not { } from)
        {
            return (variants, null);
        }

        // The launch must select fe exactly at FlashWhen's steps: only the few-row main forms (fewer rows) and the scalar kernel beside it.
        int index = variants.IndexOf(flash);
        if (index < 0 || index != variants.Count - 2 || variants.Take(index).Any(v => v.Kernel.EntryPoint != "main"))
        {
            return (variants, null);
        }

        long rowsMax = q.Symbol is null ? q.Shape[0] : Bound(Dim.Sym(q.Symbol));
        var flashRows = FlashRowsWhen(plan);
        Func<long, bool> written = rows => rows >= from && flashRows(rows);
        long first = from;
        while (first <= rowsMax && !written(first))
        {
            first++;
        }

        if (first > rowsMax)
        {
            return (variants, null);
        }

        // The codes' rows as the GEMM reads them: one row of HQ · DV codes per query row.
        long[] rowShape = [o.Shape[0], k];
        var y = new TensorRef(o.Buffer, o.ByteOffset, DataType.F32, rowShape, TensorRef.DenseStrides(rowShape), o.Symbol);
        if (ProducerQ8Copy(codes, y, written) is not { } copy)
        {
            return (variants, null);
        }

        _integerQ8Copies.Add(codes);
        _attentionCodeUnits[group.Unit] = group;

        // Decided after lowering: whether a reader takes the rows at all (else the f32 launch keeps every step), and whether every reader
        // of the codes does (the group then runs only at the other steps, and the f32 rows are skipped where only the group reads them).
        bool used = false;
        _deferredCopyChecks.Add(() =>
        {
            used = _copyReaders.ContainsKey(codes);
            group.ReadersTakeRows = used && ReadersUseCopy(codes, first, rowsMax);
        });
        bool Stores(Bindings b) => used && written(Rows(b, q));
        group.Stores = Stores;
        bool CodesOnly(Bindings b) => group.ReadersTakeRows && group.OnlyReader && group.ReadsRoot;
        KernelVariant Form(AttentionPlan forPlan, int mode, Func<Bindings, bool> when)
            => FlashVariant(forPlan, keySplits, new Dictionary<string, string>
            {
                ["O_Q8"] = mode.ToString(CultureInfo.InvariantCulture),
                ["O_Q8_LO"] = F(group.Lo),
                ["O_Q8_HI"] = F(group.Hi),
            }) with { When = when };

        List<KernelVariant> Forms(AttentionPlan forPlan) =>
        [
            Form(forPlan, 1, b => Stores(b) && !CodesOnly(b)),
            Form(forPlan, 2, b => Stores(b) && CodesOnly(b)),
        ];

        if (keySplits > 1)
        {
            // #1741: with key ranges fe writes the partials at every step as before, and the combine that merges them writes the codes.
            KernelVariant Combine(int mode, Func<Bindings, bool> when) => FlashCombineVariant(plan, keySplits, when, new Dictionary<string, string>
            {
                ["O_Q8"] = mode.ToString(CultureInfo.InvariantCulture),
                ["O_Q8_LO"] = F(group.Lo),
                ["O_Q8_HI"] = F(group.Hi),
            });
            List<KernelVariant> combine =
            [
                Combine(1, b => Stores(b) && !CodesOnly(b)),
                Combine(2, b => Stores(b) && CodesOnly(b)),
            ];
            return (variants, new AttentionSplitStore
            {
                Copy = copy,
                Stores = Stores,
                Variants = combine,
                FormsFor = _ => throw new InvalidOperationException("the combine writes the codes of key-split attention"),
                CodeScale = group.Scale,
                InCombine = true,
            });
        }

        var store = new AttentionSplitStore
        {
            Copy = copy,
            Stores = Stores,
            Variants = Forms(plan),
            FormsFor = Forms,
            CodeScale = group.Scale,
        };
        return ([.. variants.Select(v => v with { When = b => v.When(b) && !Stores(b) })], store);
    }

    /// <summary>
    /// The steps at which the code group of <paramref name="unit"/> need not run because the attention wrote its codes' q8_1 rows and every
    /// reader takes them (<see cref="PlanAttentionQ8Output"/>), or null for other units. Notes whether the group's Div reads the attention
    /// output's own rows.
    /// </summary>
    private Func<Bindings, bool>? AttentionCodesServed(LoweringUnit unit)
    {
        if (!_attentionCodeUnits.Remove(unit, out var group))
        {
            return null;
        }

        var x = group.Div.Inputs[0];
        group.ReadsRoot = RootOf(x) == group.Output && Ref(x).ByteOffset == Ref(group.Output).ByteOffset;
        var stores = group.Stores!;
        return b => group.ReadersTakeRows && stores(b);
    }
}
