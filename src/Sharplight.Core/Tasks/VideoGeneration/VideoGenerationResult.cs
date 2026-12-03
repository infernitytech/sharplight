using Sharplight.Video;

namespace Sharplight.VideoGeneration;

/// <summary>The result of <see cref="IVideoGenerator.GenerateAsync"/>.</summary>
/// <param name="Video">
/// The generated 8-bit RGB frames at their playback rate, ready for the video encoders (<see cref="VideoEncoderCatalog.SaveAsync"/>).
/// </param>
/// <param name="Seed">The seed of the initial noise.</param>
public sealed record VideoGenerationResult(VideoClip Video, long Seed);
