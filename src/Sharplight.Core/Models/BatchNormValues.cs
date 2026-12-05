using Sharplight.Tensors;

namespace Sharplight.Models;

/// <summary>
/// The per-channel affine form of an inference-time batch normalization, <c>(y − μ) · γ / √(σ² + ε) + β = y · s + t</c> with
/// <c>s = γ / √(σ² + ε)</c> and <c>t = β − μ · s</c>: the one place importers compute it (#1527). Importers emit <c>y · s + t</c>; the graph
/// optimizer folds it into the convolution or linear product before it (<c>Graph.Optimization.BatchNormFolding</c>).
/// </summary>
internal static class BatchNormValues
{
    /// <summary>The scale <c>s = γ / √(σ² + ε)</c> and shift <c>t = β − μ · s</c> per channel, computed in double and rounded to f32.</summary>
    /// <param name="gamma">The normalization scale γ.</param>
    /// <param name="beta">The normalization shift β.</param>
    /// <param name="mean">The running mean μ.</param>
    /// <param name="variance">The running variance σ².</param>
    /// <param name="epsilon">The variance epsilon ε.</param>
    /// <exception cref="ArgumentException">The four tables differ in length.</exception>
    public static (float[] Scale, float[] Shift) ScaleShift(ReadOnlySpan<float> gamma, ReadOnlySpan<float> beta, ReadOnlySpan<float> mean, ReadOnlySpan<float> variance, float epsilon)
    {
        if (beta.Length != gamma.Length || mean.Length != gamma.Length || variance.Length != gamma.Length)
        {
            throw new ArgumentException($"Batch normalization tables differ in length (γ {gamma.Length}, β {beta.Length}, μ {mean.Length}, σ² {variance.Length}).");
        }

        var scale = new float[gamma.Length];
        var shift = new float[gamma.Length];
        for (int i = 0; i < scale.Length; i++)
        {
            scale[i] = (float)(gamma[i] / Math.Sqrt((double)variance[i] + epsilon));
            shift[i] = (float)(beta[i] - ((double)mean[i] * scale[i]));
        }

        return (scale, shift);
    }

    /// <summary>
    /// The scale and shift of <see cref="ScaleShift"/> as two lazily computed f32 weights <c><paramref name="prefix"/>.scale</c> and
    /// <c><paramref name="prefix"/>.shift</c> of <paramref name="shape"/> (for example [C, 1, 1] after a convolution, [C] after a linear layer).
    /// </summary>
    /// <param name="gamma">The normalization scale γ [C], or <see langword="null"/> for a normalization without affine parameters (γ = 1).</param>
    /// <param name="beta">The normalization shift β [C], or <see langword="null"/> for a normalization without affine parameters (β = 0).</param>
    /// <param name="mean">The running mean μ [C].</param>
    /// <param name="variance">The running variance σ² [C].</param>
    /// <param name="epsilon">The variance epsilon ε.</param>
    /// <param name="prefix">The name of the normalization (the weights get <c>.scale</c> / <c>.shift</c> appended).</param>
    /// <param name="shape">The shape of both weights; it holds C elements.</param>
    /// <exception cref="ArgumentException"><paramref name="shape"/> does not hold as many elements as <paramref name="mean"/>.</exception>
    public static (WeightInfo Scale, WeightInfo Shift) Weights(WeightInfo? gamma, WeightInfo? beta, WeightInfo mean, WeightInfo variance, float epsilon, string prefix, Shape shape)
    {
        ArgumentNullException.ThrowIfNull(mean);
        ArgumentNullException.ThrowIfNull(variance);
        long channels = mean.Shape.Elements();
        if (shape.Elements() != channels)
        {
            throw new ArgumentException($"{prefix}: shape {shape} does not hold the {channels} channels of {mean.Name}.");
        }

        float[] Read(WeightInfo? w, float fill)
        {
            if (w is not null)
            {
                return WeightValues.ReadFloats(w);
            }

            var values = new float[channels];
            Array.Fill(values, fill);
            return values;
        }

        (float[] Scale, float[] Shift) Compute()
            => ScaleShift(Read(gamma, 1f), Read(beta, 0f), WeightValues.ReadFloats(mean), WeightValues.ReadFloats(variance), epsilon);

        var scale = WeightInfo.Derived(prefix + ".scale", DataType.F32, shape, () => WeightValues.ToBytes(Compute().Scale));
        var shift = WeightInfo.Derived(prefix + ".shift", DataType.F32, shape, () => WeightValues.ToBytes(Compute().Shift));
        return (scale, shift);
    }
}
