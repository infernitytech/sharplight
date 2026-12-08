using Sharplight.Tensors;

namespace Sharplight.Graph.Optimization;

/// <summary>
/// Replaces RMS normalization written out with elementary ops (exports below ONNX opset 23, traced PyTorch / hand-written LLaMA, T5 and
/// Gemma modules) by one <c>RmsNorm</c> node: <c>x · rsqrt(mean(x²) + ε)</c> over the last axis, also as <c>x / √(…)</c>,
/// <c>x · 1/√(…)</c>, <c>x · (…)^−0.5</c> or <c>x / (…)^0.5</c>, with x² as <c>Pow(x, 2)</c>, <c>Mul(x, x)</c> or <c>Square(x)</c> and ε
/// added in any order or by <c>Scale</c>. A following multiplication by a constant (or f32 weight) vector of the normalized size, on
/// either side, is absorbed as the op's weight. A form whose x is itself <c>y − mean(y)</c> is layer normalization and left to
/// <see cref="LayerNormFusion"/> whatever the pass order. Gemma's <c>1 + w</c> is an ordinary vector here. The fused op computes the
/// same function within f32 rounding; the elementary nodes are left to <see cref="DeadNodeElimination"/>.
/// </summary>
internal sealed class RmsNormFusion : IGraphPass
{
    /// <inheritdoc/>
    public string Name => GraphPasses.RmsNormFusion;

    /// <inheritdoc/>
    public bool RepeatUntilStable => true;

    /// <inheritdoc/>
    public ComputeGraph Run(ComputeGraph graph)
    {
        var uses = new ValueUses(graph);
        var rewriter = new GraphRewriter(graph);
        var absorbed = new HashSet<Node>();
        foreach (var n in graph.Nodes)
        {
            if (absorbed.Contains(n) || n.Outputs.Length != 1 || Normalized(n) is not ({ } x, double eps))
            {
                continue;
            }

            long d = x.Shape[-1].Fixed;
            var last = n;
            Value? weight = null;
            if (uses.SoleReader(n.Output) is { Op.Name: "Mul" } mul && NormalizationPatterns.VectorOperand(mul, n.Output, d, x.Rank) is { } w)
            {
                weight = NormalizationPatterns.AsVector(w, d, rewriter);
                last = mul;
            }

            List<Value> inputs = weight is null ? [x] : [x, weight];
            if (rewriter.TryRewrite(last, StandardOps.RmsNorm, Attributes.From(("eps", (float)eps)), inputs))
            {
                absorbed.Add(last);
            }
        }

        return rewriter.Build();
    }

    /// <summary>The x and ε when <paramref name="n"/> computes <c>x / √(mean(x²) + ε)</c> over the last axis.</summary>
    private static (Value, double)? Normalized(Node n)
    {
        if (n.Inputs.Length != 2 || n.Op.Name is not ("Mul" or "Div"))
        {
            return null;
        }

        if (n.Op.Name == "Div")
        {
            return Check(n.Inputs[0], root: n.Inputs[1], reciprocal: false);
        }

        return Check(n.Inputs[0], n.Inputs[1], reciprocal: true) ?? Check(n.Inputs[1], n.Inputs[0], reciprocal: true);
    }

    /// <summary>The x and ε when <c>x</c> is divided by <paramref name="root"/> (or multiplied by it when <paramref name="reciprocal"/>).</summary>
    private static (Value, double)? Check(Value x, Value root, bool reciprocal)
    {
        if (x.Rank == 0 || x.Type != DataType.F32 || x.Shape[-1].IsSymbolic || IsCentered(x)
            || NormalizationPatterns.UnderRoot(root, reciprocal) is not { } meanSquarePlusEps
            || NormalizationPatterns.MeanSquarePlusEpsilon(meanSquarePlusEps, x) is not { } eps)
        {
            return null;
        }

        return (x, eps);
    }

    /// <summary>Whether <paramref name="x"/> is <c>y − mean(y)</c> over the last axis (the layer normalization form).</summary>
    private static bool IsCentered(Value x)
        => PatternValues.Producer(x, "Sub") is { } sub && sub.Inputs[1].Producer is { } mean && NormalizationPatterns.IsLastAxisMean(mean)
           && mean.Inputs[0] == sub.Inputs[0];
}
