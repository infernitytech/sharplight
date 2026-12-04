using Sharplight.Video;

namespace Sharplight.VideoEnhancement;

/// <summary>
/// The result of <see cref="IVideoEnhancer.EnhanceAsync"/>. The frames own pooled pixels (docs/api/buffers.md, #1514): disposing the result disposes the clip and its
/// frames. The frames streamed as decoding previews are the same images, so dispose the result, not the previews.
/// </summary>
/// <param name="Video">
/// The enhanced 8-bit RGB frames, one per input frame, at the request's playback rate (24 when it gave none), ready for the video encoders
/// (<see cref="VideoEncoderCatalog.SaveAsync"/>).
/// </param>
/// <param name="Seed">The seed of the noise the model started from (models without noise report 0).</param>
public sealed record VideoEnhancementResult(VideoClip Video, long Seed) : IDisposable
{
    /// <summary>Disposes the clip and its frames. Idempotent.</summary>
    public void Dispose() => Video.Dispose();
}
