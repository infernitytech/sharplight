using Sharplight.Tensors;

namespace Sharplight.Graph.Optimization;

/// <summary>The rewrite loop shared by the passes that replace a decomposed activation by one unary node.</summary>
internal static class DecomposedActivationRewrite
{
    /// <summary>
    /// Offers every f32 <c>Mul</c> / <c>Div</c> / <c>Scale</c> node, the ops a decomposed activation ends in, to
    /// <paramref name="match"/> and replaces the ones it recognizes by the fused op applied to the activation's input.
    /// </summary>
    /// <param name="graph">The graph to rewrite.</param>
    /// <param name="match">The x and the name of the fused op when the node ends a decomposed activation, otherwise <see langword="null"/>.</param>
    /// <returns>The rewritten graph.</returns>
    public static ComputeGraph Run(ComputeGraph graph, Func<Node, ValueUses, (Value, string)?> match)
    {
        var uses = new ValueUses(graph);
        var rewriter = new GraphRewriter(graph);
        foreach (var n in graph.Nodes)
        {
            if (n.Op.Name is not ("Mul" or "Div" or "Scale") || n.Outputs.Length != 1 || n.Output.Type != DataType.F32
                || match(n, uses) is not ({ } x, string op))
            {
                continue;
            }

            rewriter.TryRewrite(n, OpRegistry.Get(op), Attributes.Empty, [x]);
        }

        return rewriter.Build();
    }
}
