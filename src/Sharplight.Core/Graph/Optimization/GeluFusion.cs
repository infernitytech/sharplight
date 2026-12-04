using Sharplight.Tensors;

namespace Sharplight.Graph.Optimization;

/// <summary>
/// Replaces GELU written out with elementary ops by one <c>Gelu</c> / <c>GeluTanh</c> node:
/// <list type="bullet">
/// <item>the exact form <c>x · 0.5 · (1 + erf(x / √2))</c> (exports below ONNX opset 20, traced <c>F.gelu</c>), and</item>
/// <item>the tanh approximation <c>x · 0.5 · (1 + tanh(√(2/π) · (x + 0.044715 · x³)))</c> (GPT-2 / BERT "gelu_new").</item>
/// </list>
/// The factors may be multiplied in any order and grouping, the constants written as products, quotients or <c>Scale</c> nodes,
/// <c>0.5 · (1 + f)</c> also as <c>0.5 + 0.5 · f</c>, and x³ as <c>Pow(x, 3)</c> or a product of x's. The fused op computes the same
/// function within f32 rounding. The elementary nodes are left to <see cref="DeadNodeElimination"/>.
/// </summary>
internal sealed class GeluFusion : IGraphPass
{
    private const double Sqrt2 = 1.4142135623730951;

    /// <summary>√(2/π), the tanh form's slope.</summary>
    private const double TanhSlope = 0.7978845608028654;

    /// <summary>The tanh form's cubic coefficient (before the slope).</summary>
    private const double TanhCubic = 0.044715;

    /// <inheritdoc/>
    public string Name => GraphPasses.GeluFusion;

    /// <inheritdoc/>
    public bool RepeatUntilStable => true;

    /// <inheritdoc/>
    public ComputeGraph Run(ComputeGraph graph)
    {
        var uses = new ValueUses(graph);
        var rewriter = new GraphRewriter(graph);
        foreach (var n in graph.Nodes)
        {
            if (n.Op.Name is not ("Mul" or "Div" or "Scale") || n.Outputs.Length != 1 || n.Output.Type != DataType.F32
                || Match(n, uses) is not ({ } x, string op))
            {
                continue;
            }

            rewriter.TryRewrite(n, OpRegistry.Get(op), Attributes.Empty, [x]);
        }

        return rewriter.Build();
    }

    /// <summary>The x and the fused op (<c>Gelu</c> or <c>GeluTanh</c>) when <paramref name="n"/> ends a decomposed GELU.</summary>
    private static (Value, string)? Match(Node n, ValueUses uses)
    {
        var factors = new List<Value>(2);
        if (ScalarExpressions.Product(n.Output, uses, factors, maxFactors: 2) is not { } coefficient || factors.Count != 2)
        {
            return null;
        }

        for (int i = 0; i < 2; i++)
        {
            var x = factors[1 - i];
            if (x.Type != DataType.F32)
            {
                continue;
            }

            foreach (var op in (ReadOnlySpan<string>)["Erf", "Tanh"])
            {
                if (ScalarExpressions.Affine(factors[i], op) is not var (f, offset, slope)
                    || !PatternValues.Close(coefficient * offset, 0.5) || !PatternValues.Close(coefficient * slope, 0.5)
                    || ScalarExpressions.Polynomial(f.Inputs[0], x) is not { } argument)
                {
                    continue;
                }

                bool exact = op == "Erf" && Is(argument, 0, 1 / Sqrt2, 0, 0);
                bool tanh = op == "Tanh" && Is(argument, 0, TanhSlope, 0, TanhSlope * TanhCubic);
                if (exact || tanh)
                {
                    return (x, exact ? "Gelu" : "GeluTanh");
                }
            }
        }

        return null;
    }

    /// <summary>Whether the polynomial's coefficients are the given ones (zero exactly where expected zero).</summary>
    private static bool Is(double[] p, params ReadOnlySpan<double> expected)
    {
        for (int k = 0; k < 4; k++)
        {
            if (expected[k] == 0 ? Math.Abs(p[k]) > 1e-7 : !PatternValues.Close(p[k], expected[k]))
            {
                return false;
            }
        }

        return true;
    }
}
