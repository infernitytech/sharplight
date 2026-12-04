using Sharplight.Tensors;

namespace Sharplight.Graph.Optimization;

/// <summary>Small helpers of the pattern passes: scalar constants, producers by op name and constant vectors.</summary>
internal static class PatternValues
{
    /// <summary>The value of a constant holding exactly one float element (any shape of ones), or <see langword="null"/>.</summary>
    public static double? Scalar(Value v)
        => HostTensor.Of(v) is { Elements: 1 } t && HostTensor.IsFloatLike(t.Type) ? t.ReadFloat(0) : null;

    /// <summary>Whether <paramref name="v"/> is a one-element float constant equal to <paramref name="expected"/> within a relative 1e-5.</summary>
    public static bool IsScalar(Value v, double expected) => Scalar(v) is { } s && Close(s, expected);

    /// <summary>Whether two constants agree within a relative 1e-5 (f32 literals of the same real number written in different ways).</summary>
    public static bool Close(double actual, double expected) => Math.Abs(actual - expected) <= 1e-5 * Math.Max(Math.Abs(expected), 1e-30);

    /// <summary>The node producing <paramref name="v"/> when its op is one of <paramref name="ops"/>, else <see langword="null"/>.</summary>
    public static Node? Producer(Value v, params ReadOnlySpan<string> ops)
    {
        if (v.Producer is not { } p)
        {
            return null;
        }

        foreach (var op in ops)
        {
            if (p.Op.Name == op)
            {
                return p;
            }
        }

        return null;
    }

    /// <summary>
    /// For a binary node with exactly one one-element float constant operand: that constant's value, with <paramref name="other"/> the
    /// index of the other operand; <see langword="null"/> otherwise.
    /// </summary>
    public static double? ScalarOperand(Node n, out int other)
    {
        other = -1;
        if (n.Inputs.Length != 2)
        {
            return null;
        }

        var a = Scalar(n.Inputs[0]);
        var b = Scalar(n.Inputs[1]);
        if (a is not null && b is null)
        {
            other = 1;
            return a;
        }

        if (b is not null && a is null)
        {
            other = 0;
            return b;
        }

        return null;
    }

    /// <summary>Whether a node is the <c>Scale</c> op without bias (y = x · scale), with that scale.</summary>
    public static bool IsPureScale(Node n, out double scale)
    {
        scale = n.Attributes.Get("scale", 1f);
        return n.Op.Name == "Scale" && n.Attributes.Get("bias", 0f) == 0f;
    }

    /// <summary>
    /// Whether <paramref name="v"/> holds <paramref name="d"/> f32 values along its last axis with every other axis 1, and broadcasting it
    /// against a tensor of rank <paramref name="rank"/> keeps that rank: a constant of any such shape or an f32 weight [d].
    /// </summary>
    public static bool IsChannelVector(Value v, long d, int rank)
        => v.Type == DataType.F32 && v.Rank <= rank && GraphFacts.IsFullyStatic(v.Shape) && v.Shape.Elements() == d
           && (v.Rank == 0 ? d == 1 : v.Shape[-1].Fixed == d)
           && (v.Kind == ValueKind.Constant ? v.ConstantData is not null : v.Kind == ValueKind.Weight && v.Rank == 1);
}
