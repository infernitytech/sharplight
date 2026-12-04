using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Graph.Optimization;

/// <summary>
/// The pieces <see cref="LayerNormFusion"/> and <see cref="RmsNormFusion"/> share: the root of a mean of squares plus ε, written in the
/// ways exporters write it, and the channel vector of a following affine multiplication or addition.
/// </summary>
internal static class NormalizationPatterns
{
    /// <summary>
    /// The value under the square root when <paramref name="root"/> is <c>√v</c> or <c>v^0.5</c> (a divisor), or, when
    /// <paramref name="reciprocal"/>, <c>rsqrt(v)</c>, <c>v^−0.5</c>, <c>Recip(√v)</c> or <c>1 / √v</c> (a factor); else <see langword="null"/>.
    /// </summary>
    public static Value? UnderRoot(Value root, bool reciprocal)
    {
        if (!reciprocal)
        {
            return PatternValues.Producer(root, "Sqrt") is { } root2 ? root2.Inputs[0]
                : PatternValues.Producer(root, "Pow") is { } half && PatternValues.IsScalar(half.Inputs[1], 0.5) ? half.Inputs[0]
                : null;
        }

        return PatternValues.Producer(root, "Rsqrt") is { } rsqrt ? rsqrt.Inputs[0]
            : PatternValues.Producer(root, "Pow") is { } pow && PatternValues.IsScalar(pow.Inputs[1], -0.5) ? pow.Inputs[0]
            : PatternValues.Producer(root, "Recip") is { } recip && PatternValues.Producer(recip.Inputs[0], "Sqrt") is { } sqrt ? sqrt.Inputs[0]
            : PatternValues.Producer(root, "Div") is { } div && PatternValues.IsScalar(div.Inputs[0], 1)
              && PatternValues.Producer(div.Inputs[1], "Sqrt") is { } sqrt2 ? sqrt2.Inputs[0]
            : null;
    }

    /// <summary>
    /// The mean of squares of <paramref name="x"/> and ε when <paramref name="v"/> is <c>mean(x²) + ε</c> over the last axis, or over
    /// <paramref name="axis"/> when given (ε added by <c>Add</c> either way round or by <c>Scale</c> with scale 1, x² as <c>Pow(x, 2)</c>,
    /// <c>Mul(x, x)</c> or <c>Square(x)</c>); else <see langword="null"/>.
    /// </summary>
    public static double? MeanSquarePlusEpsilon(Value v, Value x, int? axis = null)
    {
        if (PlusEpsilon(v) is not ({ } meanSquare, double eps) || eps < 0 || meanSquare.Producer is not { } mean
            || MeanAxis(mean) is not { } a || a != (axis ?? x.Rank - 1) || !Squares(mean.Inputs[0], x))
        {
            return null;
        }

        return eps;
    }

    /// <summary>Whether a node is the mean over exactly the last axis that keeps it (<c>Reduce</c> mode mean, keepdims).</summary>
    public static bool IsLastAxisMean(Node n) => MeanAxis(n) is { } axis && axis == n.Inputs[0].Rank - 1;

    /// <summary>
    /// The axis (counted from the front) of a node that is the mean over exactly one axis and keeps it (<c>Reduce</c> mode mean, keepdims),
    /// or <see langword="null"/>.
    /// </summary>
    public static int? MeanAxis(Node n)
    {
        if (n.Op.Name != "Reduce" || n.Attributes.Get("mode", "") != "mean" || !n.Attributes.Get("keepdims", true) || n.Inputs.Length != 1
            || n.Inputs[0].Rank == 0)
        {
            return null;
        }

        int rank = n.Inputs[0].Rank;
        return n.Attributes.Get<long[]?>("axes", null) is [var axis] && axis >= -rank && axis < rank ? (int)(axis < 0 ? axis + rank : axis) : null;
    }

    /// <summary>
    /// The per-channel operand of a binary node whose other operand is <paramref name="x"/>, varying along <paramref name="axis"/> of the
    /// rank-<paramref name="rank"/> result with <paramref name="count"/> channels (shape [C, 1, 1], [1, C, 1, 1], …), or <see langword="null"/>.
    /// </summary>
    public static ChannelVector? ChannelOperand(Node n, Value x, int axis, int rank, long count)
    {
        if (n.Inputs.Length != 2 || n.Output.Type != DataType.F32 || !n.Output.Shape.Equals(x.Shape))
        {
            return null;
        }

        int side = n.Inputs[0] == x ? 1 : n.Inputs[1] == x ? 0 : -1;
        return side >= 0 && n.Inputs[side] != x ? ChannelVector.Of(n.Inputs[side], axis, rank, count) : null;
    }

    /// <summary>
    /// A channel vector as the op's f32 [count] operand: itself when it already is one, a new constant for a constant, and for a weight a
    /// lazily read weight derived from it (named after the source, created once per source, so a package stores it once).
    /// </summary>
    public static Value AsVector(ChannelVector v, GraphRewriter rewriter)
    {
        var shape = new Shape(v.Count);
        if (v.Value.Type == DataType.F32 && v.Value.Shape.Equals(shape))
        {
            return v.Value;
        }

        return v.IsWeight
            ? ChannelVector.Create(rewriter, $"{ChannelVector.Key(v.Value)}#vector", shape, v.Value.Weight, v.Read)
            : rewriter.NewConstant(v.Value.Name, DataType.F32, shape, WeightValues.ToBytes(v.Read()));
    }

    /// <summary>The vector operand of a binary node whose other operand is <paramref name="x"/>, or <see langword="null"/>.</summary>
    public static Value? VectorOperand(Node n, Value x, long d, int rank)
    {
        if (n.Inputs.Length != 2 || n.Output.Shape.Rank != rank)
        {
            return null;
        }

        int side = n.Inputs[0] == x ? 1 : n.Inputs[1] == x ? 0 : -1;
        return side >= 0 && n.Inputs[side] != x && PatternValues.IsChannelVector(n.Inputs[side], d, rank) ? n.Inputs[side] : null;
    }

    /// <summary>A channel vector as the op's [d] operand (constants of shape [1, …, d] become a [d] constant with the same bytes).</summary>
    public static Value AsVector(Value v, long d, GraphRewriter rewriter)
        => v.Rank == 1 ? v : rewriter.NewConstant(v.Name, DataType.F32, new Shape(d), v.ConstantData!);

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
}
