using System.Runtime.InteropServices;
using Sharplight.Tensors;

namespace Sharplight.Graph.Optimization;

/// <summary>
/// Replaces layer normalization written out with elementary ops (exports below ONNX opset 17, traced PyTorch / hand-written
/// modules) by one <c>LayerNorm</c> node: <c>d = x − mean(x)</c> over the last axis, normalized as <c>d / √(mean(d²) + ε)</c>,
/// <c>d · rsqrt(mean(d²) + ε)</c>, <c>d · 1/√(…)</c>, <c>d / (mean(d²) + ε)^0.5</c> or <c>d · (mean(d²) + ε)^−0.5</c>, with d² as
/// <c>Pow(d, 2)</c>, <c>Mul(d, d)</c> or <c>Square(d)</c> and ε added in any order or by <c>Scale</c>. A following multiplication by a
/// constant (or f32 weight) vector of the normalized size and addition of one are absorbed as the op's scale and bias. The fused op
/// computes the same function within f32 rounding; the elementary nodes are left to <see cref="DeadNodeElimination"/>.
/// </summary>
internal sealed class LayerNormFusion : IGraphPass
{
    /// <inheritdoc/>
    public string Name => GraphPasses.LayerNormFusion;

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
            Value? scale = null;
            Value? bias = null;
            if (uses.SoleReader(n.Output) is { Op.Name: "Mul" } mul && NormalizationPatterns.VectorOperand(mul, n.Output, d, x.Rank) is { } s)
            {
                scale = s;
                last = mul;
                if (uses.SoleReader(mul.Output) is { Op.Name: "Add" } add && NormalizationPatterns.VectorOperand(add, mul.Output, d, x.Rank) is { } b)
                {
                    bias = b;
                    last = add;
                }
            }

            // Without an affine Mul the scale is ones (the form every backend's LayerNorm takes).
            List<Value> inputs = [x, scale is null ? Ones(last.Output.Name + ".scale", d, rewriter) : NormalizationPatterns.AsVector(scale, d, rewriter)];
            if (bias is not null)
            {
                inputs.Add(NormalizationPatterns.AsVector(bias, d, rewriter));
            }

            if (rewriter.TryRewrite(last, StandardOps.LayerNorm, Attributes.From(("eps", (float)eps)), inputs))
            {
                absorbed.Add(last);
            }
        }

        return rewriter.Build();
    }

    /// <summary>The x and ε when <paramref name="n"/> computes <c>(x − mean(x)) / √(mean((x − mean(x))²) + ε)</c> over the last axis.</summary>
    private static (Value, double)? Normalized(Node n)
    {
        // d · r or d / s, with r = 1 / s.
        Value d;
        Value? denominator = null;
        Value? reciprocal = null;
        switch (n.Op.Name)
        {
            case "Div" when n.Inputs.Length == 2:
                d = n.Inputs[0];
                denominator = n.Inputs[1];
                break;
            case "Mul" when n.Inputs.Length == 2:
                int side = PatternValues.Producer(n.Inputs[0], "Sub") is not null ? 0 : 1;
                d = n.Inputs[side];
                reciprocal = n.Inputs[1 - side];
                break;
            default:
                return null;
        }

        if (PatternValues.Producer(d, "Sub") is not { } sub || sub.Inputs[1].Producer is not { } mean || !NormalizationPatterns.IsLastAxisMean(mean)
            || mean.Inputs[0] != sub.Inputs[0] || sub.Inputs[0] is not { Rank: > 0 } x || x.Type != DataType.F32 || x.Shape[-1].IsSymbolic
            || !d.Shape.Equals(x.Shape))
        {
            return null;
        }

        // The variance plus ε under the root: √v, v^0.5, or as reciprocal rsqrt(v), 1/√v, v^−0.5.
        if (NormalizationPatterns.UnderRoot(denominator ?? reciprocal!, reciprocal is not null) is not { } variancePlusEps
            || NormalizationPatterns.MeanSquarePlusEpsilon(variancePlusEps, d) is not { } eps)
        {
            return null;
        }

        return (x, eps);
    }

    /// <summary>An f32 constant [d] of ones.</summary>
    private static Value Ones(string name, long d, GraphRewriter rewriter)
    {
        var data = new byte[d * sizeof(float)];
        MemoryMarshal.Cast<byte, float>(data.AsSpan()).Fill(1f);
        return rewriter.NewConstant(name, DataType.F32, new Shape(d), data);
    }
}
