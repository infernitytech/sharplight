using Sharplight.Vision;

namespace Sharplight.VideoGeneration;

/// <summary>What to generate (<see cref="IVideoGenerator"/>).</summary>
public sealed record VideoGenerationRequest
{
    /// <summary>The text prompt.</summary>
    public required string Prompt { get; init; }

    /// <summary>What the video should not show (classifier-free guidance's negative conditioning), or <see langword="null"/> for the model's default.</summary>
    public string? NegativePrompt { get; init; }

    /// <summary>
    /// The first frame for image-to-video generation (resized to the output size), or <see langword="null"/> for
    /// text-to-video. Needs a model that supports it (<see cref="VideoGenerationCapabilities.SupportsImage"/>).
    /// </summary>
    public RgbImage? Image { get; init; }

    /// <summary>
    /// The last frame for first-and-last-frame generation (resized to the output size), or <see langword="null"/>. Needs a model that
    /// supports it (<see cref="VideoGenerationCapabilities.SupportsLastImage"/>) and, unless the model takes keyframes independently
    /// (<see cref="VideoGenerationCapabilities.SupportsLastImageAlone"/>), a start <see cref="Image"/>.
    /// </summary>
    public RgbImage? LastImage { get; init; }

    /// <summary>
    /// Reference media for reference-to-video generation — pictures, videos and audio clips the prompt refers to, in order — or empty
    /// (the default). Needs a model that takes references; <see cref="VideoGenerationCapabilities.MaxReferences"/> and the per-kind limits
    /// tell how many. The caller keeps ownership of the media.
    /// </summary>
    public IReadOnlyList<VideoReference> References { get; init; } = [];
}
