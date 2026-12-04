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
            if (uses.SoleReader(n.Output) is { Op.Name: "Mul" } mul && VectorOperand(mul, n.Output, d, x.Rank) is { } s)
            {
                scale = s;
                last = mul;
                if (uses.SoleReader(mul.Output) is { Op.Name: "Add" } add && VectorOperand(add, mul.Output, d, x.Rank) is { } b)
                {
                    bias = b;
                    last = add;
                }
            }

            // Without an affine Mul the scale is ones (the form every backend's LayerNorm takes).
            List<Value> inputs = [x, scale is null ? Ones(last.Output.Name + ".scale", d, rewriter) : AsVector(scale, d, rewriter)];
            if (bias is not null)
            {
                inputs.Add(AsVector(bias, d, rewriter));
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

        if (PatternValues.Producer(d, "Sub") is not { } sub || sub.Inputs[1].Producer is not { } mean || !IsLastAxisMean(mean)
            || mean.Inputs[0] != sub.Inputs[0] || sub.Inputs[0] is not { Rank: > 0 } x || x.Type != DataType.F32 || x.Shape[-1].IsSymbolic
            || !d.Shape.Equals(x.Shape))
        {
            return null;
        }

        // The variance plus ε under the root: √v, v^0.5, or as reciprocal rsqrt(v), 1/√v, v^−0.5.
        Value? variancePlusEps = null;
        if (denominator is not null)
        {
            variancePlusEps = PatternValues.Producer(denominator, "Sqrt") is { } sqrt ? sqrt.Inputs[0]
                : PatternValues.Producer(denominator, "Pow") is { } pow && PatternValues.IsScalar(pow.Inputs[1], 0.5) ? pow.Inputs[0]
                : null;
        }
        else if (reciprocal is not null)
        {
            variancePlusEps = PatternValues.Producer(reciprocal, "Rsqrt") is { } rsqrt ? rsqrt.Inputs[0]
                : PatternValues.Producer(reciprocal, "Pow") is { } pow && PatternValues.IsScalar(pow.Inputs[1], -0.5) ? pow.Inputs[0]
                : PatternValues.Producer(reciprocal, "Recip") is { } recip && PatternValues.Producer(recip.Inputs[0], "Sqrt") is { } sqrt ? sqrt.Inputs[0]
                : PatternValues.Producer(reciprocal, "Div") is { } div && PatternValues.IsScalar(div.Inputs[0], 1)
                  && PatternValues.Producer(div.Inputs[1], "Sqrt") is { } sqrt2 ? sqrt2.Inputs[0]
                : null;
        }

        if (variancePlusEps is null || PlusEpsilon(variancePlusEps) is not ({ } variance, double eps) || eps < 0
            || variance.Producer is not { } varianceMean || !IsLastAxisMean(varianceMean) || !Squares(varianceMean.Inputs[0], d))
        {
            return null;
        }

        return (x, eps);
    }

    /// <summary>The variance and ε of <c>v + ε</c> (<c>Add</c> either way round, or <c>Scale</c> with scale 1).</summary>
    private static (Value, double)? PlusEpsilon(Value v)
    {
        if (PatternValues.Producer(v, "Add") is { } add && PatternValues.ScalarOperand(add, out int other) is { } eps)
        {
            return (add.Inputs[other], eps);
        }

        if (PatternValues.Producer(v, "Scale") is { } scale && scale.Attributes.Get("scale", 1f) == 1f)
        {
            return (scale.Inputs[0], scale.Attributes.Get("bias", 0f));
        }

        return null;
    }

    /// <summary>Whether <paramref name="square"/> is d² (<c>Pow(d, 2)</c>, <c>Mul(d, d)</c> or <c>Square(d)</c>).</summary>
    private static bool Squares(Value square, Value d)
        => square.Producer is { } p
           && (p.Op.Name == "Mul" && p.Inputs.Length == 2 && p.Inputs[0] == d && p.Inputs[1] == d
               || p.Op.Name == "Pow" && p.Inputs[0] == d && PatternValues.IsScalar(p.Inputs[1], 2)
               || p.Op.Name == "Square" && p.Inputs[0] == d);

    /// <summary>Whether a node is the mean over exactly the last axis that keeps it (<c>Reduce</c> mode mean, keepdims).</summary>
    private static bool IsLastAxisMean(Node n)
    {
        if (n.Op.Name != "Reduce" || n.Attributes.Get("mode", "") != "mean" || !n.Attributes.Get("keepdims", true) || n.Inputs.Length != 1)
        {
            return false;
        }

        int rank = n.Inputs[0].Rank;
        return n.Attributes.Get<long[]?>("axes", null) is [var axis] && (axis == rank - 1 || axis == -1);
    }

    /// <summary>The vector operand of a binary node whose other operand is <paramref name="x"/>, or <see langword="null"/>.</summary>
    private static Value? VectorOperand(Node n, Value x, long d, int rank)
    {
        if (n.Inputs.Length != 2 || n.Output.Shape.Rank != rank)
        {
            return null;
        }

        int side = n.Inputs[0] == x ? 1 : n.Inputs[1] == x ? 0 : -1;
        return side >= 0 && n.Inputs[side] != x && PatternValues.IsChannelVector(n.Inputs[side], d, rank) ? n.Inputs[side] : null;
    }

    /// <summary>An f32 constant [d] of ones.</summary>
    private static Value Ones(string name, long d, GraphRewriter rewriter)
    {
        var data = new byte[d * sizeof(float)];
        MemoryMarshal.Cast<byte, float>(data.AsSpan()).Fill(1f);
        return rewriter.NewConstant(name, DataType.F32, new Shape(d), data);
    }

    /// <summary>A channel vector as the op's [d] operand (constants of shape [1, …, d] become a [d] constant with the same bytes).</summary>
    private static Value AsVector(Value v, long d, GraphRewriter rewriter)
        => v.Rank == 1 ? v : rewriter.NewConstant(v.Name, DataType.F32, new Shape(d), v.ConstantData!);
}
