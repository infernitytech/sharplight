using Sharplight.Vision;

namespace Sharplight.ImageGeneration;

/// <summary>
/// The result of <see cref="IImageGenerator.GenerateAsync"/>. The images own pooled pixels (docs/api/buffers.md, #1514): dispose the result (or the images
/// you keep) to return them.
/// </summary>
/// <param name="Images">The generated 8-bit RGB images (<see cref="Sharplight.Images.PngCodec"/> saves them).</param>
/// <param name="Seed">The seed of the first image's noise; image i used <c>Seed + i</c>.</param>
public sealed record ImageGenerationResult(IReadOnlyList<RgbImage> Images, long Seed) : IDisposable
{
    /// <summary>Disposes every image. Idempotent.</summary>
    public void Dispose()
    {
        foreach (var image in Images)
        {
            image.Dispose();
        }
    }
}
