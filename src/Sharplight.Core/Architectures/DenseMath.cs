using System.Numerics;

namespace Sharplight.Architectures;

/// <summary>Host-side dense vector helpers shared by the speech synthesizers' small embedding and projection modules.</summary>
internal static class DenseMath
{
    /// <summary>The dot product of two equally long spans.</summary>
    /// <param name="a">The first vector.</param>
    /// <param name="b">The second vector.</param>
    internal static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        var sum = Vector<float>.Zero;
        int i = 0;
        for (; i <= a.Length - Vector<float>.Count; i += Vector<float>.Count)
        {
            sum += new Vector<float>(a[i..]) * new Vector<float>(b[i..]);
        }

        float total = Vector.Sum(sum);
        for (; i < a.Length; i++)
        {
            total += a[i] * b[i];
        }

        return total;
    }

    /// <summary>A dense layer <c>y = W · x + b</c> with <paramref name="weight"/> as <c>[outputs, inputs]</c> rows.</summary>
    /// <param name="weight">The row-major weight.</param>
    /// <param name="bias">The bias, or null for none.</param>
    /// <param name="x">The input vector.</param>
    /// <param name="inputs">The input width.</param>
    internal static float[] Linear(float[] weight, float[]? bias, ReadOnlySpan<float> x, int inputs)
    {
        int outputs = weight.Length / inputs;
        var y = new float[outputs];
        for (int o = 0; o < outputs; o++)
        {
            y[o] = Dot(weight.AsSpan(o * inputs, inputs), x) + (bias is null ? 0f : bias[o]);
        }

        return y;
    }

    /// <summary>Adds <paramref name="values"/> element-wise to <paramref name="target"/>.</summary>
    /// <param name="target">The accumulator.</param>
    /// <param name="values">The added values (at least as long as <paramref name="target"/>).</param>
    internal static void AddInPlace(Span<float> target, ReadOnlySpan<float> values)
    {
        for (int i = 0; i < target.Length; i++)
        {
            target[i] += values[i];
        }
    }
}
