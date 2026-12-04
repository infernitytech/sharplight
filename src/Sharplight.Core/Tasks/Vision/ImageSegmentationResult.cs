namespace Sharplight.Vision;

/// <summary>
/// The result of <see cref="IPromptableSegmenter.SegmentAsync(RgbImage, SegmentationPrompt, ImageSegmentationOptions?, CancellationToken)"/>. It owns
/// its masks (docs/api/buffers.md, #1514): disposing it disposes every <see cref="SegmentMask"/>, which returns their pooled pixels.
/// </summary>
/// <param name="Masks">The candidate masks in the model's order.</param>
/// <param name="ObjectScore">The model's logit that the prompt hits an object (above 0: likely).</param>
public sealed record ImageSegmentationResult(IReadOnlyList<SegmentMask> Masks, float ObjectScore) : IDisposable
{
    /// <summary>The candidate with the highest predicted IoU.</summary>
    public SegmentMask Best => Masks.MaxBy(m => m.Score) ?? throw new InvalidOperationException("The segmentation has no masks.");

    /// <summary>Disposes every mask. Idempotent.</summary>
    public void Dispose()
    {
        foreach (var mask in Masks)
        {
            mask.Dispose();
        }
    }
}
