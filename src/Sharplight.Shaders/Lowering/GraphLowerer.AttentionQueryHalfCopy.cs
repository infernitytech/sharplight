using System.Globalization;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// <paramref name="plan"/> reading its queries from the f16 copy of its fused Q / K / V projection (<see cref="ProducerKvHalfCopy"/>
    /// holding the query columns too, #1720) with <c>fe</c>'s <c>Q_F16</c> staging, or null: bidirectional attention predicted to read
    /// them so (<see cref="KvHalfCopy.ExpectedQueries"/>), whose queries are a [T, H, D] view of the copy's query columns (before its
    /// K / V columns) in 8-value groups and 16-byte alignment, on <c>fe</c> without split f16 products (<c>FA_SPLIT</c>: the queries' lo
    /// parts are not in the copy), so that the fragments hold the bits of <c>fe</c>'s own conversion.
    /// </summary>
    private AttentionPlan? QueryHalfPlan(AttentionPlan plan)
    {
        var n = plan.Node;
        if (!plan.Full || !_kvHalfCopies.TryGetValue(RootOf(n.Inputs[0]), out var copy) || !copy.ExpectedQueries.Contains(n) || SplitFlash(plan)
            || plan.D % 8 != 0 || CopyColumns(plan.Q, copy) is not { } columns || columns.End > copy.KvColumn0
            || CopyView(plan.Q, copy, copy.Column0) is not { } view || view.Strides[0] % 8 != 0 || view.Strides[1] % 8 != 0 || view.ByteOffset % 16 != 0)
        {
            return null;
        }

        var macros = new Dictionary<string, string>(plan.Macros)
        {
            ["Q_F16"] = "1",
            ["QS0"] = view.Strides[0].ToString(CultureInfo.InvariantCulture),
            ["QS1"] = view.Strides[1].ToString(CultureInfo.InvariantCulture),
        };
        return plan.WithQuery(view, macros);
    }

    /// <summary>
    /// The <c>fe</c> forms of <paramref name="queryHalf"/> (<see cref="QueryHalfPlan"/>) at the steps <paramref name="when"/> (those where
    /// the attention launch selects <c>fe</c>): the twin of the launch's <c>fe</c> variant (<paramref name="variants"/>' second last) for
    /// a launch of its own and, with <paramref name="splitOut"/>, its variants' twins (<see cref="AttentionSplitStore.FormsFor"/>) and its own
    /// variants without those steps. Removes the steps from <paramref name="variants"/> and records that the attention reads its queries
    /// from the copy there (<see cref="KvHalfCopy.TakenQueries"/>). Null (nothing changed) when a twin is not <c>fe</c>.
    /// </summary>
    private (List<KernelVariant> Plain, List<KernelVariant>? SplitOut, List<KernelVariant>? SplitOutHalf)? QueryHalfForms(AttentionPlan plan,
        AttentionPlan queryHalf, Func<Bindings, bool> when, int keySplits, ref List<KernelVariant> variants, AttentionSplitStore? splitOut)
    {
        var fe = variants[^2];
        var twin = FlashVariant(queryHalf, keySplits);
        var splitTwins = splitOut?.FormsFor(queryHalf);
        if (twin.Kernel.EntryPoint != "fe" || (splitTwins is not null && splitTwins.Any(v => v.Kernel.EntryPoint != "fe")))
        {
            return null;
        }

        List<KernelVariant> plain = [twin with { When = b => when(b) && fe.When(b) }];
        List<KernelVariant>? half = null;
        List<KernelVariant>? rest = null;
        if (splitOut is not null)
        {
            half = [.. splitTwins!.Zip(splitOut.Variants, (t, v) => t with { When = b => when(b) && v.When(b) })];
            rest = [.. splitOut.Variants.Select(v => v with { When = b => !when(b) && v.When(b) })];
        }

        variants = [.. variants.Select(v => v with { When = b => !when(b) && v.When(b) })];
        _kvHalfCopies[RootOf(plan.Node.Inputs[0])].TakenQueries[plan.Node] = when;
        return (plain, rest, half);
    }
}
