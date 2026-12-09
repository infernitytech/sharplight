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
    /// <summary>
    /// The denoising steps run per image (#2276): the request's <see cref="ImageGenerationOptions.Steps"/> or the model's default
    /// (<see cref="ImageGenerationDefaults.Steps"/>), less what an image-to-image run skips (<see cref="ImageGenerationRequest.Strength"/> below 1),
    /// and the base model's plus the refiner's steps with a refiner. The whole call ran <c>Steps × Images.Count</c> of them. 0 when the
    /// generator does not report it.
    /// </summary>
    public int Steps { get; init; }

    /// <summary>
    /// The guidance scale of the run (#2276): the request's <see cref="ImageGenerationOptions.GuidanceScale"/> or the model's default
    /// (<see cref="ImageGenerationDefaults.GuidanceScale"/>). 0 when the generator does not report it.
    /// </summary>
    public float GuidanceScale { get; init; }

    /// <summary>Disposes every image. Idempotent.</summary>
    public void Dispose()
    {
        foreach (var image in Images)
        {
            image.Dispose();
        }
    }
}
