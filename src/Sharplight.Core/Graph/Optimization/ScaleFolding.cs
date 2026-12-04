using Sharplight.Tensors;

namespace Sharplight.Graph.Optimization;

/// <summary>
/// Folds a constant scale into the <c>BatchMatMul</c> it scales: <c>Mul(p, c)</c>, <c>Mul(c, p)</c>, <c>Div(p, c)</c> or
/// <c>Scale(p)</c> without bias, with c a one-element constant and p an f32 product read by nothing else, becomes the product with
/// its <c>alpha</c> multiplied by the scale (attention scores <c>Q·Kᵀ / √d</c>: one pass over the scores fewer, and the form
/// <see cref="AttentionFusion"/> matches). The product applies the scale to its accumulated sums, so the result matches the separate
/// multiplication within f32 rounding. The unscaled product is left to <see cref="DeadNodeElimination"/>.
/// </summary>
internal sealed class ScaleFolding : IGraphPass
{
    /// <inheritdoc/>
    public string Name => GraphPasses.ScaleFolding;

    /// <inheritdoc/>
    public bool RepeatUntilStable => true;

    /// <inheritdoc/>
    public ComputeGraph Run(ComputeGraph graph)
    {
        var uses = new ValueUses(graph);
        var rewriter = new GraphRewriter(graph);
        var folded = new HashSet<Node>();
        foreach (var n in graph.Nodes)
        {
            if (n.Outputs.Length != 1 || n.Writes.Length > 0 || ScaleOf(n) is not ({ } product, double scale)
                || product.Producer is not { Op.Name: "BatchMatMul" } bmm || folded.Contains(bmm)
                || product.Type != DataType.F32 || !uses.OnlyReadBy(product, n) || !double.IsFinite(scale) || scale == 0)
            {
                continue;
            }

            var a = bmm.Attributes;
            float alpha = (float)(a.Get("alpha", 1f) * scale);
            if (!float.IsFinite(alpha) || alpha == 0)
            {
                continue;
            }

            if (rewriter.TryRewrite(n, bmm.Op, a.With("alpha", alpha), bmm.Inputs))
            {
                folded.Add(bmm);
            }
        }

        return rewriter.Build();
    }

    /// <summary>The scaled operand and the scale of a scaling node, or <see langword="null"/>.</summary>
    private static (Value, double)? ScaleOf(Node n)
    {
        switch (n.Op.Name)
        {
            case "Mul" when PatternValues.ScalarOperand(n, out int other) is { } c:
                return (n.Inputs[other], c);
            case "Div" when PatternValues.ScalarOperand(n, out int other) is { } c && other == 0:
                return (n.Inputs[0], 1.0 / c);
            case "Scale" when PatternValues.IsPureScale(n, out double scale):
                return (n.Inputs[0], scale);
            default:
                return null;
        }
    }
}
