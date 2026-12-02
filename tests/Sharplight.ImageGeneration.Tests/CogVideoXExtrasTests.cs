using Sharplight.VideoGeneration;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>#767 pieces that need no model: the dynamic guidance ramp and latent previews with a bias row.</summary>
public sealed class CogVideoXExtrasTests
{
    [Fact]
    public void DynamicGuidanceRampsFromOnePlusTheScaleDownToOne()
    {
        Assert.Equal(7f, VideoDiffusionGenerator.DynamicGuidanceScale(6f, 0, 50), 5);
        // Halfway the ramp is still near the top: ((n − i) / n)^5 = 1/32.
        Assert.Equal(1 + 6 * (1 - Math.Cos(Math.PI / 32)) / 2, VideoDiffusionGenerator.DynamicGuidanceScale(6f, 25, 50), 5);
        Assert.Equal(1f, VideoDiffusionGenerator.DynamicGuidanceScale(6f, 49, 50), 5);
        float previous = float.MaxValue;
        for (int i = 0; i < 50; i++)
        {
            float scale = VideoDiffusionGenerator.DynamicGuidanceScale(6f, i, 50);
            Assert.True(scale <= previous, $"step {i}: {scale} after {previous}");
            previous = scale;
        }
    }

    [Fact]
    public void LatentPreviewAddsTheBiasRow()
    {
        // Two channels, one pixel: rgb = latent · factors (+ bias in the third row).
        float[] latent = [0.5f, -0.25f];
        float[] factors = [1f, 0f, 0.5f, 0f, 1f, 0.5f];
        var plain = LatentPreview.Render(latent, 2, 1, 1, factors);
        var biased = LatentPreview.Render(latent, 2, 1, 1, [.. factors, -0.5f, 0.25f, 0f]);
        static byte Byte(float v) => (byte)Math.Clamp(MathF.Round((v + 1f) * 127.5f), 0f, 255f);
        Assert.Equal(new[] { Byte(0.5f), Byte(-0.25f), Byte(0.125f) }, plain.Rgb.ToArray());
        Assert.Equal(new[] { Byte(0f), Byte(0f), Byte(0.125f) }, biased.Rgb.ToArray());
    }
}
