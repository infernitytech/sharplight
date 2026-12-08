using System.Globalization;
using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// The row-ranged f16 copy of bidirectional attention's output that the key-range combine writes for the o projection (#1797, as
    /// LayerNorm's #1708 copy: the projection's <c>x→ranged f16</c> conversion then does not run), with the output's rows of HQ x DV values
    /// and the flags of the rows reaching 2^15: where every reader of the output is an f16 tensor-core GEMM (<see cref="PrefillCopyCode(Value, long, bool)"/>: rows of HQ x DV values, through the reshape)
    /// and the combine runs at exactly the step row counts <paramref name="flashRows"/> holds for. On devices with 8x8 fragments only
    /// (<see cref="SmallFragments"/>: Metal, the one target measured); <c>SHARPLIGHT_ATTN_O_F16_COPY=0</c> disables it. Null when it does not apply.
    /// </summary>
    private (TensorRef Half, TensorRef Rows, TensorRef Flags, Func<long, bool> Written)? AttentionHalfCopy(AttentionPlan plan, Func<long, bool>? flashRows)
    {
        var o = plan.Output;
        long k = plan.HQ * plan.DV;
        if (flashRows is null || !DiagnosticSwitches.AttentionOutputHalfCopy || !DiagnosticSwitches.F16RangeGuard || !SmallFragments || !plan.Full
            || plan.Runs is not null || plan.Seq is not null || plan.Sinks is not null || _launchCondition is not null || k % 8 != 0
            || o.Type != DataType.F32 || !o.IsDense || o.Buffer != _arena || o.Rank != 3 || o.Shape[1] != plan.HQ || o.Shape[2] != plan.DV
            || PrefillCopyCode(plan.Node.Output, k, throughReshapes: true) is not { Code: ActivationCode.F16, MaxRows: long.MaxValue, ReaderK: var readerK } || readerK != k)
        {
            return null;
        }

        long[] shape = [o.Shape[0], k];
        var rows = new TensorRef(o.Buffer, o.ByteOffset, DataType.F32, shape, TensorRef.DenseStrides(shape), o.Symbol);
        if (ProducerHalfCopy(plan.Node.Output, rows, flashRows) is not { } half)
        {
            return null;
        }

        return (half, rows, RangeFlags(o.Symbol is null ? o.Shape[0] : Bound(Dim.Sym(o.Symbol))), flashRows);
    }

    /// <summary>
    /// <see cref="AttentionHalfCopy"/> written by <c>fa</c> itself where it runs in one key range (<c>O_F16</c> in its output store, #1813: the
    /// combine's copy of #1797 for attention without key ranges, as Metal runs ViT-B/16 / DINOv2-L): when the launch's <paramref name="variants"/>
    /// are the few-row <c>main</c> forms, <paramref name="flash"/> (<c>fa</c>, no key ranges, sinks or split products) and the scalar kernel, without
    /// a runs table. Returns the f32 launch's variants (none selected at <c>fa</c>'s steps) and the <c>O_F16</c> launch's variants (1 below the
    /// step row count from which every reader takes the copy, 2 from there) with the copy, or the variants unchanged and null.
    /// </summary>
    private (List<KernelVariant> Variants, (List<KernelVariant> Variants, (TensorRef Half, TensorRef Rows, TensorRef Flags, Func<long, bool> Written) Copy)? Store)
        PlanFlashHalfCopy(AttentionPlan plan, List<KernelVariant> variants, KernelVariant? flash, int keySplits)
    {
        if (flash is not { Kernel.EntryPoint: "fa" } || keySplits != 1 || SplitFlash(plan) || plan.Runs is not null)
        {
            return (variants, null);
        }

        // The launch must select fa exactly at FlashWhen's steps: only the few-row main forms (fewer rows) and the scalar kernel beside it.
        int index = variants.IndexOf(flash);
        if (index < 0 || index != variants.Count - 2 || variants.Take(index).Any(v => v.Kernel.EntryPoint != "main")
            || AttentionHalfCopy(plan, FlashRowsWhen(plan)) is not { } copy)
        {
            return (variants, null);
        }

        var q = plan.Q;
        var value = plan.Node.Output;
        long skipFrom = long.MaxValue;
        long firstRow = Math.Max(SplitMaxRows + 1, plan.FlashRows);
        _deferredCopyChecks.Add(() => skipFrom = ReadersUseCopyFrom(value, firstRow));
        var stores = flash.When;
        KernelVariant Form(int mode, Func<Bindings, bool> when)
            => FlashVariant(plan, keySplits, new Dictionary<string, string> { ["O_F16"] = mode.ToString(CultureInfo.InvariantCulture) }) with { When = when };
        List<KernelVariant> forms =
        [
            Form(1, b => stores(b) && Rows(b, q) < skipFrom),
            Form(2, b => stores(b) && Rows(b, q) >= skipFrom),
        ];
        return ([.. variants.Select(v => v with { When = b => v.When(b) && !stores(b) })], (forms, copy));
    }

    /// <summary>
    /// The key-range combine of <paramref name="plan"/> writing the o projection's f16 input <paramref name="copy"/> too (<c>O_F16</c>; 2 from
    /// the step row count on which every reader takes the copy: no f32 rows but the values reaching 2^15), then the copy's range fixup.
    /// </summary>
    private void EmitFlashCombineHalfCopy(AttentionPlan plan, TensorRef part, Dictionary<string, string> macros, Func<Bindings, bool> when,
        (TensorRef Half, TensorRef Rows, TensorRef Flags, Func<long, bool> Written) copy)
    {
        var q = plan.Q;
        var o = plan.Output;
        var value = plan.Node.Output;
        long skipFrom = long.MaxValue;
        long firstRow = Math.Max(SplitMaxRows + 1, plan.FlashRows);
        _deferredCopyChecks.Add(() => skipFrom = ReadersUseCopyFrom(value, firstRow));
        CompiledKernel Combine(int mode)
            => Lib("attention.slang", "combine", new Dictionary<string, string>(macros) { ["O_F16"] = mode.ToString(CultureInfo.InvariantCulture) });
        Emit($"attention {value.Name} combine f16 copy", [plan.Node],
            [
                new KernelVariant(b => when(b) && Rows(b, q) < skipFrom, Combine(1), b => new Grid((uint)plan.HQ, (uint)Rows(b, q))),
                new KernelVariant(b => when(b) && Rows(b, q) >= skipFrom, Combine(2), b => new Grid((uint)plan.HQ, (uint)Rows(b, q))),
            ],
            [Pointer(part), Pointer(o), Pointer(o), Pointer(copy.Half), Pointer(copy.Flags), TokenArg(q)],
            [part], [o, copy.Half, copy.Flags]);
        EmitRangeFixup($"attention {value.Name}", [plan.Node], copy.Rows, copy.Half, copy.Flags, plan.HQ * plan.DV, b => Rows(b, q), TokenArg(q), when,
            fromHalf: true);
    }
}
