using Sharplight.Video;

namespace Sharplight.VideoEnhancement;

/// <summary>The result of <see cref="IVideoEnhancer.EnhanceAsync"/>.</summary>
/// <param name="Video">
/// The enhanced 8-bit RGB frames, one per input frame, at the request's playback rate (24 when it gave none), ready for the video encoders
/// (<see cref="VideoEncoderCatalog.SaveAsync"/>).
/// </param>
/// <param name="Seed">The seed of the noise the model started from (models without noise report 0).</param>
public sealed record VideoEnhancementResult(VideoClip Video, long Seed);
