using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>Whether attention scores may be computed with f16 products, judged from the query / key RMS norm scales.</summary>
internal static class AttentionPrecision
{
    /// <summary>The largest product of query-scale and key-scale maxima that keeps the f16 rounding of the scores small.</summary>
    private const float F16ProductBound = 50f;

    /// <summary>
    /// Whether the block's RMS norm scales (<c>{prefix}norm_q.weight</c>, <c>{prefix}norm_k.weight</c>) bound the scores well enough for f16
    /// products; true when a scale is absent or not a float weight.
    /// </summary>
    public static bool F16Safe(Func<string, WeightInfo?> weights, string prefix)
    {
        var q = weights(prefix + "norm_q.weight");
        var k = weights(prefix + "norm_k.weight");
        if (q is null || k is null || !WeightValues.IsFloat(q.Type) || !WeightValues.IsFloat(k.Type))
        {
            return true;
        }

        return WeightValues.ReadFloats(q).Max(MathF.Abs) * WeightValues.ReadFloats(k).Max(MathF.Abs) <= F16ProductBound;
    }
}
