namespace Sharplight.ImageGeneration;

/// <summary>Helpers of flow-matching samples x = σ·ε + (1 - σ)·x₀.</summary>
internal static class FlowInterpolation
{
    /// <summary>Noises <paramref name="original"/> to noise level <paramref name="sigma"/>.</summary>
    public static void AddNoise(float sigma, ReadOnlySpan<float> original, ReadOnlySpan<float> noise, Span<float> sample)
    {
        for (int i = 0; i < sample.Length; i++)
        {
            sample[i] = sigma * noise[i] + (1f - sigma) * original[i];
        }
    }
}
