using Sharplight.Video;

namespace Sharplight.VideoEnhancement;

/// <summary>
/// Progress of <see cref="IVideoEnhancer.EnhanceStreamingAsync"/>: an update when a stage of a batch starts, one with the batch's frames when its
/// decoding has finished, and a last one with the result. The shape follows <see cref="VideoGeneration.VideoGenerationUpdate"/>; the steps are
/// the batches of frames the request is enhanced in.
/// </summary>
/// <param name="Phase">What is running.</param>
/// <param name="Step">The batch of frames the update belongs to (0-based; the last batch on the <see cref="VideoEnhancementPhase.Completed"/> update).</param>
/// <param name="TotalSteps">Batches in the request.</param>
/// <param name="Result">The whole result on the last update; <see langword="null"/> before.</param>
/// <param name="Preview">
/// The finished frames of the batch, in order and at the result's frame rate, on the <see cref="VideoEnhancementPhase.Decoding"/> update that ends
/// its decoding; otherwise <see langword="null"/>.
/// </param>
public sealed record VideoEnhancementUpdate(VideoEnhancementPhase Phase, int Step, int TotalSteps, VideoEnhancementResult? Result = null,
    VideoClip? Preview = null);
