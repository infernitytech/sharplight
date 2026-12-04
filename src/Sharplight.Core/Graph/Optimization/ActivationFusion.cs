using Sharplight.Tensors;

namespace Sharplight.Graph.Optimization;

/// <summary>
/// Replaces activations written out with elementary ops by one unary node, so the backends' epilogue and elementwise fusion see a
/// single op:
/// <list type="bullet">
/// <item>SiLU / Swish <c>x · sigmoid(x)</c> and <c>x / (1 + exp(−x))</c> become <c>Silu</c>;</item>
/// <item>HardSwish <c>x · HardSigmoid(x)</c> (alpha 1/6, beta 0.5), <c>x · Clip(x + 3, 0, 6) / 6</c> and the ReLU6 written as
/// <c>Min(Max(x + 3, 0), 6)</c> (or <c>Min(Relu(x + 3), 6)</c>) become <c>HardSwish</c> (x · relu6(x + 3) / 6);</item>
/// <item>Mish <c>x · tanh(softplus(x))</c> and <c>x · tanh(log(1 + exp(x)))</c> become <c>Mish</c>.</item>
/// </list>
/// The factors may be multiplied in any order and grouping and the constants written as products, quotients or <c>Scale</c> nodes. The
/// x of the product must be the very value the activation reads. There is no fused GLU op: after this pass SwiGLU / GeGLU is
/// <c>Silu(a) · b</c>, which the backends' elementwise fusion already runs as one kernel. The elementary nodes are left to
/// <see cref="DeadNodeElimination"/>.
/// </summary>
internal sealed class ActivationFusion : IGraphPass
{
    private const double Tolerance = 1e-7;

    /// <inheritdoc/>
    public string Name => GraphPasses.ActivationFusion;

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

    /// <summary>The x and the fused op when <paramref name="n"/> ends a decomposed activation.</summary>
    private static (Value, string)? Match(Node n, ValueUses uses)
    {
        if (n.Op.Name == "Div" && n.Inputs.Length == 2 && MatchDivSilu(n, uses) is { } silu)
        {
            return (silu, "Silu");
        }

        var factors = new List<Value>(2);
        if (ScalarExpressions.Product(n.Output, uses, factors, maxFactors: 2) is not { } coefficient || factors.Count != 2)
        {
            return null;
        }

        for (int i = 0; i < 2; i++)
        {
            var x = factors[1 - i];
            var s = factors[i];
            if (x.Type != DataType.F32 || s.Producer is not { Outputs.Length: 1 } p)
            {
                continue;
            }

            if (PatternValues.Close(coefficient, 1))
            {
                if (p.Op.Name == "Sigmoid" && p.Inputs[0] == x)
                {
                    return (x, "Silu");
                }

                if (IsMishGate(p, x))
                {
                    return (x, "Mish");
                }

                if (p.Op.Name == "HardSigmoid" && p.Inputs[0] == x && PatternValues.Close(p.Attributes.Get("alpha", 0.2f), 1.0 / 6)
                    && PatternValues.Close(p.Attributes.Get("beta", 0.5f), 0.5))
                {
                    return (x, "HardSwish");
                }
            }

            if (Relu6(s, out var pre, out double hi) && ScalarExpressions.Polynomial(pre, x) is { } a
                && Math.Abs(a[2]) <= Tolerance && Math.Abs(a[3]) <= Tolerance
                && PatternValues.Close(a[1] / hi, 1.0 / 6) && PatternValues.Close(a[0] / hi, 0.5) && PatternValues.Close(coefficient * hi, 1))
            {
                return (x, "HardSwish");
            }
        }

        return null;
    }

    /// <summary>The x of <c>x / (1 + exp(−x))</c>, or <see langword="null"/>.</summary>
    private static Value? MatchDivSilu(Node div, ValueUses uses)
    {
        var x = div.Inputs[0];
        if (x.Type != DataType.F32 || ScalarExpressions.Affine(div.Inputs[1], "Exp") is not var (exp, offset, slope)
            || !PatternValues.Close(offset, 1) || !PatternValues.Close(slope, 1))
        {
            return null;
        }

        var factors = new List<Value>(1);
        return ScalarExpressions.Product(exp.Inputs[0], uses, factors, 1) is { } c && factors.Count == 1 && factors[0] == x && PatternValues.Close(c, -1) ? x : null;
    }

    /// <summary>Whether <paramref name="gate"/> is <c>tanh(softplus(x))</c> or <c>tanh(log(1 + exp(x)))</c>.</summary>
    private static bool IsMishGate(Node gate, Value x)
    {
        if (gate.Op.Name != "Tanh" || gate.Inputs[0].Producer is not { } inner)
        {
            return false;
        }

        if (inner.Op.Name == "Softplus")
        {
            return inner.Inputs[0] == x;
        }

        return inner.Op.Name == "Log" && ScalarExpressions.Affine(inner.Inputs[0], "Exp") is var (exp, offset, slope)
               && PatternValues.Close(offset, 1) && PatternValues.Close(slope, 1) && exp.Inputs[0] == x;
    }

    /// <summary>
    /// Whether <paramref name="v"/> is relu6-like, <c>min(max(p, 0), hi)</c> for a constant hi, written as <c>Clip</c>, <c>Min(Max(…))</c>,
    /// <c>Max(Min(…))</c> or <c>Min(Relu(…))</c>.
    /// </summary>
    private static bool Relu6(Value v, out Value pre, out double hi)
    {
        pre = v;
        hi = 0;
        if (v.Producer is not { Outputs.Length: 1 } p)
        {
            return false;
        }

        switch (p.Op.Name)
        {
            case "Clip" when p.Attributes.Get("min", float.NegativeInfinity) == 0f && p.Attributes.Get("max", float.PositiveInfinity) is var max
                && float.IsFinite(max) && max > 0:
                pre = p.Inputs[0];
                hi = max;
                return true;
            case "Min" when PatternValues.ScalarOperand(p, out int other) is { } c && c > 0:
                var inner = p.Inputs[other].Producer;
                if (inner is { Op.Name: "Relu", Outputs.Length: 1 })
                {
                    pre = inner.Inputs[0];
                }
                else if (inner is { Op.Name: "Max", Outputs.Length: 1 } && PatternValues.ScalarOperand(inner, out int o2) is 0)
                {
                    pre = inner.Inputs[o2];
                }
                else
                {
                    return false;
                }

                hi = c;
                return true;
            case "Max" when PatternValues.ScalarOperand(p, out int other) is 0:
                if (p.Inputs[other].Producer is { Op.Name: "Min", Outputs.Length: 1 } min && PatternValues.ScalarOperand(min, out int o3) is { } c3 && c3 > 0)
                {
                    pre = min.Inputs[o3];
                    hi = c3;
                    return true;
                }

                return false;
            default:
                return false;
        }
    }
}
