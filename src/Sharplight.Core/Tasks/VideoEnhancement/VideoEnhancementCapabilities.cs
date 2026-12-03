namespace Sharplight.VideoEnhancement;

/// <summary>
/// The sizes and frame counts a video enhancer works on (<see cref="IVideoEnhancer.Capabilities"/>); the default values of the options are in
/// <see cref="VideoEnhancementDefaults"/>.
/// </summary>
public sealed record VideoEnhancementCapabilities
{
    /// <summary>The network works on sizes that are multiples of this many pixels; other sizes are padded and cropped back.</summary>
    public int SizeMultiple { get; init; } = 1;

    /// <summary>
    /// Batches hold 1 + k · this many frames (the temporal compression of a causal video VAE); shorter batches are padded with copies of their last
    /// frame.
    /// </summary>
    public int FrameMultiple { get; init; } = 1;
}
