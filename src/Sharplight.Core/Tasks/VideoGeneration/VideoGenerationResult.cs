using Sharplight.Video;

namespace Sharplight.VideoGeneration;

/// <summary>
/// The result of <see cref="IVideoGenerator.GenerateAsync"/>. The frames own pooled pixels (docs/api/buffers.md, #1514): disposing the result disposes the clip and its
/// frames. The frames streamed as decoding previews are the same images, so dispose the result, not the previews.
/// </summary>
/// <param name="Video">
/// The generated 8-bit RGB frames at their playback rate, ready for the video encoders (<see cref="VideoEncoderCatalog.SaveAsync"/>).
/// </param>
/// <param name="Seed">The seed of the initial noise.</param>
public sealed record VideoGenerationResult(VideoClip Video, long Seed) : IDisposable
{
    /// <summary>Disposes the clip and its frames. Idempotent.</summary>
    public void Dispose() => Video.Dispose();
}
