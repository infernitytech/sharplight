using Sharplight.Video;

namespace Sharplight.VideoGeneration;

/// <summary>Progress of <see cref="IVideoGenerator.GenerateStreamingAsync"/>.</summary>
/// <param name="Phase">What is running.</param>
/// <param name="Step">Units of <paramref name="Phase"/> completed (denoising steps, or decoded frames).</param>
/// <param name="TotalSteps">Units of <paramref name="Phase"/> in the request.</param>
/// <param name="Result">The finished video on the last update; <see langword="null"/> before.</param>
/// <param name="Preview">
/// Frames to show while the request runs, otherwise <see langword="null"/>. During <see cref="VideoGenerationPhase.Denoising"/>: low-resolution
/// preview frames of the current estimate (one per latent frame, at latent resolution) when <see cref="VideoGenerationOptions.PreviewInterval"/>
/// asks for them at this step. During <see cref="VideoGenerationPhase.Decoding"/>: the final frames decoded by this update, in order.
/// </param>
public sealed record VideoGenerationUpdate(VideoGenerationPhase Phase, int Step, int TotalSteps, VideoGenerationResult? Result = null,
    VideoClip? Preview = null);
