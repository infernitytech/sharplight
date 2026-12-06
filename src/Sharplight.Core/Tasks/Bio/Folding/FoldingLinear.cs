using Sharplight.Models;

namespace Sharplight.Bio;

/// <summary>
/// An <c>nn.Linear</c> of the host folding head: the weight transposed to [In, Out] (the right operand of <see cref="FoldingMath.MatMul"/>) and the
/// optional bias.
/// </summary>
internal sealed class FoldingLinear
{
    private FoldingLinear(float[] transposed, float[]? bias, int inputs, int outputs)
    {
        Transposed = transposed;
        Bias = bias;
        Inputs = inputs;
        Outputs = outputs;
    }

    /// <summary>The weight, [In, Out].</summary>
    public float[] Transposed { get; }

    /// <summary>The bias [Out], or <see langword="null"/>.</summary>
    public float[]? Bias { get; }

    /// <summary>Input features.</summary>
    public int Inputs { get; }

    /// <summary>Output features.</summary>
    public int Outputs { get; }

    /// <summary>Reads <c>{module}.weight</c> [Out, In] and, when present, <c>{module}.bias</c>.</summary>
    /// <param name="weights">The model's weights.</param>
    /// <param name="module">The module name.</param>
    /// <exception cref="InvalidDataException">The weight is missing or not a matrix.</exception>
    public static FoldingLinear Read(IReadOnlyDictionary<string, WeightInfo> weights, string module)
    {
        if (!weights.TryGetValue(module + ".weight", out var w) || w.Shape.Rank != 2)
        {
            throw new InvalidDataException($"ESMFold: '{module}.weight' is missing or not a matrix.");
        }

        int outputs = (int)w.Shape[0].Fixed;
        int inputs = (int)w.Shape[1].Fixed;
        var values = WeightValues.ReadFloats(w);
        var transposed = new float[values.Length];
        for (int o = 0; o < outputs; o++)
        {
            for (int i = 0; i < inputs; i++)
            {
                transposed[i * outputs + o] = values[o * inputs + i];
            }
        }

        float[]? bias = weights.TryGetValue(module + ".bias", out var b) ? WeightValues.ReadFloats(b) : null;
        return new FoldingLinear(transposed, bias, inputs, outputs);
    }

    /// <summary><paramref name="y"/>[rows, Out] = <paramref name="x"/>[rows, In] · Wᵀ + b.</summary>
    /// <param name="x">The input rows.</param>
    /// <param name="y">The output rows.</param>
    /// <param name="rows">Rows.</param>
    public void Apply(float[] x, float[] y, int rows) => FoldingMath.MatMul(x, Transposed, Bias, y, rows, Inputs, Outputs);

    /// <summary>The product as a new array.</summary>
    /// <param name="x">The input rows.</param>
    /// <param name="rows">Rows.</param>
    public float[] Apply(float[] x, int rows)
    {
        var y = new float[(long)rows * Outputs];
        Apply(x, y, rows);
        return y;
    }

    /// <summary>Rows [<paramref name="r0"/>, <paramref name="r1"/>) of the product on the calling thread (for fused per-block work).</summary>
    /// <param name="x">The input rows (indexed from row 0).</param>
    /// <param name="y">The output rows (indexed from row 0).</param>
    /// <param name="r0">First row.</param>
    /// <param name="r1">End row.</param>
    public void ApplyRows(ReadOnlySpan<float> x, Span<float> y, int r0, int r1)
        => FoldingMath.MatMulRows(x, Transposed, Bias, y, r0, r1, Inputs, Outputs);
}
