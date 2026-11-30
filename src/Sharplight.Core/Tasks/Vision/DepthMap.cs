namespace Sharplight.Vision;

/// <summary>The result of <see cref="IDepthEstimator.EstimateAsync"/>: one value per pixel, row-major.</summary>
/// <param name="Width">Width in pixels.</param>
/// <param name="Height">Height in pixels.</param>
/// <param name="Values">The depth values (relative inverse depth for Depth Anything: larger is nearer), <c>Width · Height</c> entries.</param>
public sealed record DepthMap(int Width, int Height, ReadOnlyMemory<float> Values)
{
    /// <summary>The smallest value.</summary>
    public float Min => Values.IsEmpty ? 0 : Reduce(Values.Span, MathF.Min);

    /// <summary>The largest value.</summary>
    public float Max => Values.IsEmpty ? 0 : Reduce(Values.Span, MathF.Max);

    /// <summary>The map scaled to 0..255 (the smallest value to 0, the largest to 255), one byte per pixel; a new array the caller owns.</summary>
    public byte[] ToGrayscale()
    {
        float min = Min;
        float range = Max - min;
        ReadOnlySpan<float> values = Values.Span;
        var result = new byte[values.Length];
        for (int i = 0; i < result.Length; i++)
        {
            result[i] = range > 0 ? (byte)Math.Clamp((values[i] - min) / range * 255f + 0.5f, 0, 255) : (byte)0;
        }

        return result;
    }

    private static float Reduce(ReadOnlySpan<float> values, Func<float, float, float> pick)
    {
        float result = values[0];
        for (int i = 1; i < values.Length; i++)
        {
            result = pick(result, values[i]);
        }

        return result;
    }
}
