using System.Globalization;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// The o projection's block-scaled (or block-split) rows written by <c>fe</c>'s epilogue (<c>O_SPLIT</c>, #1712; see
    /// <see cref="PlanAttentionSplitOutput"/>): the rows, the steps whose attention runs the <c>O_SPLIT</c> launch instead of the f32 one and
    /// that launch's variants.
    /// </summary>
    private sealed class AttentionSplitStore
    {
        /// <summary>The rows in <c>split_blocks</c>' layout (<see cref="SplitRowBytes"/> per row of HQ · DV values), registered in <see cref="_splitCopies"/>.</summary>
        public required TensorRef Copy { get; init; }

        /// <summary>Steps whose attention runs the <c>O_SPLIT</c> launch instead of the f32 one.</summary>
        public required Func<Bindings, bool> Stores { get; init; }

        /// <summary>The <c>O_SPLIT</c> launch's variants: <c>fe</c> writing the f32 rows too (<c>O_SPLIT</c> 1), or the split rows only (2).</summary>
        public required List<KernelVariant> Variants { get; init; }

        /// <summary>
        /// <see cref="Variants"/> (same steps) built for another plan of the same attention: the one reading its queries from the
        /// projection's f16 copy (<see cref="QueryHalfPlan"/>, #1720).
        /// </summary>
        public required Func<AttentionPlan, List<KernelVariant>> FormsFor { get; init; }

        /// <summary>
        /// The quantization scale of an <c>O_Q8</c> store (<see cref="PlanAttentionQ8Output"/>, #1715: the rows are integer q8_1 codes, the
        /// scale the launch's last argument), or null for the split rows of <c>O_SPLIT</c>.
        /// </summary>
        public float? CodeScale { get; init; }

        /// <summary>
        /// Whether <see cref="Variants"/> are <c>combine</c> forms of key-split attention writing the codes (<c>O_Q8</c> with
        /// <c>FA_KSPLIT</c> &gt; 1, #1741): <c>fe</c>'s launch stays as it is and <see cref="EmitFlashCombine"/> emits them.
        /// </summary>
        public bool InCombine { get; init; }
    }

    /// <summary>
    /// Plans the o projection's plain f16 rows of <paramref name="plan"/>'s attention from <c>fe</c>'s epilogue (<c>O_H16</c> in attention.slang,
    /// #1748): before, <c>fe</c> stored f32 rows and the o projection (an f16 tensor-core GEMM) converted them with <c>to_f16_ranged</c>. As
    /// <see cref="PlanAttentionSplitOutput"/> (the same launch shapes: the few-row <c>main</c> forms, <paramref name="flash"/> and the scalar
    /// kernel; bidirectional <c>fe</c> on the register softmax without key ranges), for single f16 products (no <c>FA_SPLIT</c>) over f32 or
    /// f16 V, a static row count at which <c>fe</c> runs, and an output whose every reader is an f16 tensor-core GEMM at every row count
    /// (<see cref="PrefillCopyCode(Value, long, bool)"/>, through the reshape to rows of HQ · DV values). The copy is plain f16 (no range
    /// scales, flags or fixup): each output value is a convex combination of V values that <c>fe</c> holds as f16, so it lies in f16's range.
    /// Returns the f32 launch's variants (none selected at the store's steps) and the store (<see cref="AttentionSplitStore.Copy"/> of type
    /// F16), or the variants unchanged and null. <c>SHARPLIGHT_ATTN_O_F16_COPY=0</c> disables it.
    /// </summary>
    private (List<KernelVariant> Variants, AttentionSplitStore? Store) PlanAttentionHalfOutput(AttentionPlan plan, List<KernelVariant> variants,
        KernelVariant? flash, int keySplits)
    {
        var value = plan.Node.Output;
        var o = plan.Output;
        var q = plan.Q;
        long k = plan.HQ * plan.DV;
        if (!DiagnosticSwitches.AttentionOutputHalfCopy || flash is null || keySplits != 1 || plan.Runs is not null || plan.Sinks is not null
            || _launchCondition is not null || _opt.MatMulInputStatistics is not null || _opt.SubgroupSize != 32 || !EncoderFlash(plan) || CausalFlash(plan)
            || !RegisterSoftmax(plan) || SplitFlash(plan) || plan.Cross || plan.DV % 2 != 0 || (plan.V.Type != DataType.F32 && plan.V.Type != DataType.F16)
            || !(_compiler.CompilesCuda(_opt.Target) || _opt.Has(DeviceFeatures.MatrixMmaLayout))
            || value.Type != DataType.F32 || o.Type != DataType.F32 || !o.IsDense || o.Buffer != _arena || o.Rank != 3 || o.Shape[1] * o.Shape[2] != k
            || o.Symbol is not null || q.Symbol is not null || RootOf(value) != value
            || PrefillCopyCode(value, k, throughReshapes: true) is not { Code: ActivationCode.F16, MaxRows: long.MaxValue, ReaderK: var readerK } || readerK != k)
        {
            return (variants, null);
        }

        // The launch must select fe exactly at FlashWhen's steps: only the few-row main forms (fewer rows) and the scalar kernel beside it.
        int index = variants.IndexOf(flash);
        long rows = q.Shape[0];
        if (index < 0 || index != variants.Count - 2 || variants.Take(index).Any(v => v.Kernel.EntryPoint != "main")
            || rows <= MatvecMaxRows || !FlashRowsWhen(plan)(rows))
        {
            return (variants, null);
        }

        long[] rowShape = [o.Shape[0], k];
        var y = new TensorRef(o.Buffer, o.ByteOffset, DataType.F32, rowShape, TensorRef.DenseStrides(rowShape), o.Symbol);
        if (ProducerHalfCopy(value, y, r => r == rows, bounded: true) is not { } copy)
        {
            return (variants, null);
        }

        // Decided after lowering: whether a reader takes the copy at all (else the f32 launch keeps the step), and whether every reader
        // does (the f32 rows are then skipped).
        bool used = false;
        bool only = false;
        _deferredCopyChecks.Add(() =>
        {
            used = _copyReaders.ContainsKey(value);
            only = ReadersUseCopyFrom(value, rows, rows) == rows;
        });
        bool Stores(Bindings b) => used && Rows(b, q) == rows;
        KernelVariant Form(AttentionPlan forPlan, int mode, Func<Bindings, bool> when)
            => FlashVariant(forPlan, keySplits, new Dictionary<string, string> { ["O_H16"] = mode.ToString(CultureInfo.InvariantCulture) }) with { When = when };
        List<KernelVariant> Forms(AttentionPlan forPlan) =>
        [
            Form(forPlan, 1, b => Stores(b) && !only),
            Form(forPlan, 2, b => Stores(b) && only),
        ];

        var store = new AttentionSplitStore
        {
            Copy = copy,
            Stores = Stores,
            Variants = Forms(plan),
            FormsFor = Forms,
        };
        return ([.. variants.Select(v => v with { When = b => v.When(b) && !Stores(b) })], store);
    }

    /// <summary>
    /// Plans the o projection's split rows of <paramref name="plan"/>'s attention from <c>fe</c>'s epilogue (<c>O_SPLIT</c> in attention.slang,
    /// #1712): before, <c>fe</c> stored f32 rows and the o projection (a split-f16 GEMM) converted them in a <c>split_rows</c> launch of its own.
    /// When the launch's <paramref name="variants"/> are the few-row <c>main</c> forms, <paramref name="flash"/> (bidirectional <c>fe</c> on the
    /// register softmax without key ranges or split head dimensions, DV a multiple of 32: whole 32-value blocks per head) and the scalar
    /// kernel, without a runs table or launch condition, and a split-f16 GEMM reads the output (dense f32 rows of the arena, HQ · DV values
    /// per row) as x (<see cref="SplitReaderCode"/>): the rows are registered in <see cref="_splitCopies"/> as block-scaled rows
    /// (<see cref="ActivationCode.ScaledF16Blocks"/>, single f16 products) or block-split rows (<see cref="ActivationCode.SplitF16Blocks"/>),
    /// which such a GEMM reads with <c>X_BLOCKS</c> (<see cref="ReadsBlockSplit"/>), written at the steps where <c>fe</c> runs and the GEMM
    /// does (more than <see cref="MatvecMaxRows"/> rows). Smaller steps, and steps whose reader takes x otherwise, keep the f32 launch; once
    /// every reader takes the rows (<see cref="ReadersUseCopyFrom"/>, after lowering) the epilogue skips the f32 rows. Returns the f32
    /// launch's variants (none selected at the steps of the <c>O_SPLIT</c> launch) and the store, or the variants unchanged and null.
    /// <c>SHARPLIGHT_ATTN_SPLIT_OUT=0</c> disables it.
    /// </summary>
    private (List<KernelVariant> Variants, AttentionSplitStore? Store) PlanAttentionSplitOutput(AttentionPlan plan, List<KernelVariant> variants,
        KernelVariant? flash, int keySplits)
    {
        var value = plan.Node.Output;
        var o = plan.Output;
        var q = plan.Q;
        long k = plan.HQ * plan.DV;
        if (!DiagnosticSwitches.AttentionSplitOutput || flash is null || keySplits != 1 || plan.Runs is not null || _launchCondition is not null
            || _opt.MatMulInputStatistics is not null || _opt.SubgroupSize != 32 || !EncoderFlash(plan) || CausalFlash(plan) || !RegisterSoftmax(plan)
            || FeDimensionSplit(plan) != 1 || plan.DV % 32 != 0 || plan.Cross
            || !(_compiler.CompilesCuda(_opt.Target) || _opt.Has(DeviceFeatures.MatrixMmaLayout))
            || value.Type != DataType.F32 || o.Type != DataType.F32 || !o.IsDense || o.Buffer != _arena || o.Rank != 3 || o.Shape[1] * o.Shape[2] != k
            || RootOf(value) != value || _splitCopies.ContainsKey(value))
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
        if (SplitReaderCode(value, k, rowsMax) is not { } readerCode)
        {
            return (variants, null);
        }

        var code = BlockCodeOf(readerCode == ActivationCode.ScaledF16);
        var flashRows = FlashRowsWhen(plan);
        Func<long, bool> written = rows => rows > MatvecMaxRows && flashRows(rows);
        long first = MatvecMaxRows + 1;
        while (first <= rowsMax && !written(first))
        {
            first++;
        }

        if (first > rowsMax)
        {
            return (variants, null);
        }

        long[] rowShape = [o.Shape[0], k];
        var y = new TensorRef(o.Buffer, o.ByteOffset, DataType.F32, rowShape, TensorRef.DenseStrides(rowShape), o.Symbol);
        var copy = AddSplitCopy(value, y, code, written);

        // Decided after lowering: whether a reader takes the rows at all (else the f32 launch keeps every step), and from which step
        // every reader does (the f32 rows are then skipped).
        bool used = false;
        long skipFrom = long.MaxValue;
        _deferredCopyChecks.Add(() =>
        {
            used = _copyReaders.ContainsKey(value);
            skipFrom = ReadersUseCopyFrom(value, first, rowsMax);
        });
        bool Stores(Bindings b) => used && written(Rows(b, q));
        var halves = code == ActivationCode.ScaledF16Blocks ? "1" : "2";
        KernelVariant Form(AttentionPlan forPlan, int mode, Func<Bindings, bool> when)
            => FlashVariant(forPlan, keySplits, new Dictionary<string, string>
            {
                ["O_SPLIT"] = mode.ToString(CultureInfo.InvariantCulture),
                ["O_SPLIT_HALVES"] = halves,
            }) with { When = when };
        List<KernelVariant> Forms(AttentionPlan forPlan) =>
        [
            Form(forPlan, 1, b => Stores(b) && Rows(b, q) < skipFrom),
            Form(forPlan, 2, b => Stores(b) && Rows(b, q) >= skipFrom),
        ];

        var store = new AttentionSplitStore
        {
            Copy = copy,
            Stores = Stores,
            Variants = Forms(plan),
            FormsFor = Forms,
        };
        return ([.. variants.Select(v => v with { When = b => v.When(b) && !Stores(b) })], store);
    }
}
