using Sharplight.Models;

namespace Sharplight.Bio;

/// <summary>An <c>nn.LayerNorm</c> of the host folding head (epsilon 1e-5, PyTorch's default, which every ESMFold norm uses).</summary>
internal sealed class FoldingLayerNorm
{
    private const float Eps = 1e-5f;

    private FoldingLayerNorm(float[] weight, float[] bias)
    {
        Weight = weight;
        Bias = bias;
    }

    /// <summary>The scale [C].</summary>
    public float[] Weight { get; }

    /// <summary>The shift [C].</summary>
    public float[] Bias { get; }

    /// <summary>Channels.</summary>
    public int Channels => Weight.Length;

    /// <summary>Reads <c>{module}.weight</c> and <c>{module}.bias</c>.</summary>
    /// <param name="weights">The model's weights.</param>
    /// <param name="module">The module name.</param>
    /// <exception cref="InvalidDataException">A tensor is missing.</exception>
    public static FoldingLayerNorm Read(IReadOnlyDictionary<string, WeightInfo> weights, string module)
    {
        if (!weights.TryGetValue(module + ".weight", out var w) || !weights.TryGetValue(module + ".bias", out var b))
        {
            throw new InvalidDataException($"ESMFold: layer norm '{module}' is missing.");
        }

        return new FoldingLayerNorm(WeightValues.ReadFloats(w), WeightValues.ReadFloats(b));
    }

    /// <summary>Normalizes every row of <paramref name="x"/> into <paramref name="y"/> (may be <paramref name="x"/>).</summary>
    /// <param name="x">The input [rows, C].</param>
    /// <param name="y">The output [rows, C].</param>
    /// <param name="rows">Rows.</param>
    public void Apply(float[] x, float[] y, int rows) => FoldingMath.LayerNorm(x, y, rows, Weight, Bias, Eps);

    /// <summary>The normalized rows as a new array.</summary>
    /// <param name="x">The input [rows, C].</param>
    /// <param name="rows">Rows.</param>
    public float[] Apply(float[] x, int rows)
    {
        var y = new float[x.Length];
        Apply(x, y, rows);
        return y;
    }

    /// <summary>Normalizes one row.</summary>
    /// <param name="x">The row.</param>
    /// <param name="y">The output (may be <paramref name="x"/>).</param>
    public void ApplyRow(ReadOnlySpan<float> x, Span<float> y) => FoldingMath.LayerNormRow(x, y, Weight, Bias, Eps);
}
