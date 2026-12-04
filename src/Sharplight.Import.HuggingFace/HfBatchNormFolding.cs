using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>Folds the inference-time batch normalization that follows a convolution into the convolution's weight and bias.</summary>
internal static class HfBatchNormFolding
{
    /// <summary>
    /// <c>w' = w · γ / √(σ² + ε)</c> per output channel and <c>b' = β − μ · γ / √(σ² + ε)</c>, as two lazily computed F32 weights.
    /// </summary>
    /// <param name="conv">The convolution weight [O, I, KH, KW].</param>
    /// <param name="gamma">The normalization scale [O].</param>
    /// <param name="beta">The normalization shift [O].</param>
    /// <param name="mean">The running mean [O].</param>
    /// <param name="variance">The running variance [O].</param>
    /// <param name="epsilon">The variance epsilon.</param>
    /// <param name="convBias">The convolution's own bias [O], or null for a bias-free convolution.</param>
    /// <param name="name">The canonical name of the folded convolution (without <c>.weight</c> / <c>.bias</c>).</param>
    public static (WeightInfo Weight, WeightInfo Bias) Fold(WeightInfo conv, WeightInfo gamma, WeightInfo beta, WeightInfo mean, WeightInfo variance, float epsilon, string name, WeightInfo? convBias = null)
    {
        long outputs = conv.Shape[0].Fixed;
        float[] Scale()
        {
            var g = WeightValues.ReadFloats(gamma);
            var v = WeightValues.ReadFloats(variance);
            return [.. g.Select((value, i) => value / MathF.Sqrt(v[i] + epsilon))];
        }

        var weight = WeightInfo.Derived(name + ".weight", DataType.F32, conv.Shape, () =>
        {
            var w = WeightValues.ReadFloats(conv);
            var scale = Scale();
            long per = w.Length / outputs;
            for (long o = 0; o < outputs; o++)
            {
                for (long i = 0; i < per; i++)
                {
                    w[o * per + i] *= scale[o];
                }
            }

            return WeightValues.ToBytes(w);
        });
        var bias = WeightInfo.Derived(name + ".bias", DataType.F32, new Shape(outputs), () =>
        {
            var scale = Scale();
            var b = WeightValues.ReadFloats(beta);
            var m = WeightValues.ReadFloats(mean);
            var own = convBias is null ? null : WeightValues.ReadFloats(convBias);
            return WeightValues.ToBytes([.. b.Select((value, i) => value - ((m[i] - (own?[i] ?? 0f)) * scale[i]))]);
        });
        return (weight, bias);
    }
}
