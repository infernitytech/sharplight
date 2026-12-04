using Sharplight.Tensors;

namespace Sharplight.Graph.Optimization;

/// <summary>
/// Folds a constant scale into the <c>BatchMatMul</c> it scales: <c>Mul(p, c)</c>, <c>Mul(c, p)</c>, <c>Div(p, c)</c> or
/// <c>Scale(p)</c> without bias, with c a one-element constant and p an f32 product read by nothing else, becomes the product with
/// its <c>alpha</c> multiplied by the scale (attention scores <c>Q·Kᵀ / √d</c>: one pass over the scores fewer, and the form
/// <see cref="AttentionFusion"/> matches). The product applies the scale to its accumulated sums, so the result matches the separate
/// multiplication within f32 rounding. A scale applied to an operand before the product (the query scaled before <c>Q·Kᵀ</c>, or √ of the
/// scale on each of Q and K, also before the head split's reshape and permutation) is folded the same way. The unscaled product is left
/// to <see cref="DeadNodeElimination"/>.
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
        foreach (var bmm in graph.Nodes)
        {
            if (bmm.Op.Name == "BatchMatMul" && bmm.Writes.Length == 0)
            {
                FoldOperandScales(bmm, uses, rewriter);
            }
        }

        var folded = new HashSet<Node>();
        foreach (var n in graph.Nodes)
        {
            if (n.Outputs.Length != 1 || n.Writes.Length > 0 || ScaleOf(n) is not ({ } product, double scale)
                || product.Producer is not { Op.Name: "BatchMatMul" } bmm || folded.Contains(bmm)
                || product.Type != DataType.F32 || !uses.OnlyReadBy(product, n) || !double.IsFinite(scale) || scale == 0)
            {
                continue;
            }

            var (op, a) = rewriter.OpOf(bmm);
            float alpha = (float)(a.Get("alpha", 1f) * scale);
            if (!float.IsFinite(alpha) || alpha == 0)
            {
                continue;
            }

            if (rewriter.TryRewrite(n, op, a.With("alpha", alpha), rewriter.InputsOf(bmm)))
            {
                folded.Add(bmm);
            }
        }

        return rewriter.Build();
    }

    /// <summary>
    /// Folds scales applied to the operands of <paramref name="bmm"/> before the product (<c>(Q · c) · Kᵀ</c>, or <c>√c</c> on each of Q
    /// and K) into its alpha. The scaled value may reach the product through reshapes and permutations (the head split); it and every view
    /// on the way must be read by its next node alone, and the scale must keep the operand's shape. The views then read the unscaled value.
    /// </summary>
    private static void FoldOperandScales(Node bmm, ValueUses uses, GraphRewriter rewriter)
    {
        double factor = 1;
        var substitutions = new List<(Value Scaled, Value Unscaled)>();
        for (int side = 0; side < 2 && bmm.Inputs[0] != bmm.Inputs[1]; side++)
        {
            var v = bmm.Inputs[side];
            var reader = bmm;
            for (int depth = 0; depth < 4 && v.Producer is { Op.Name: "Reshape" or "Permute" } view && uses.OnlyReadBy(v, reader); depth++)
            {
                reader = view;
                v = view.Inputs[0];
            }

            if (v.Producer is not { } scaling || scaling.Writes.Length > 0 || ScaleOf(scaling) is not ({ } unscaled, double scale)
                || !uses.OnlyReadBy(v, reader) || v.Type != DataType.F32 || !unscaled.Shape.Equals(v.Shape) || !double.IsFinite(scale) || scale == 0
                || !rewriter.CanSubstitute(v, rewriter.Resolve(unscaled)))
            {
                continue;
            }

            factor *= scale;
            substitutions.Add((v, unscaled));
        }

        var (op, a) = rewriter.OpOf(bmm);
        float alpha = (float)(a.Get("alpha", 1f) * factor);
        if (substitutions.Count == 0 || !float.IsFinite(alpha) || alpha == 0 || !rewriter.TryRewrite(bmm, op, a.With("alpha", alpha), rewriter.InputsOf(bmm)))
        {
            return;
        }

        foreach (var (scaled, unscaled) in substitutions)
        {
            rewriter.Substitute(scaled, unscaled);
        }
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
