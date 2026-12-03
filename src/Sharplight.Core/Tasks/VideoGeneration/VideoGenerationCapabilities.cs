namespace Sharplight.VideoGeneration;

/// <summary>
/// What a video generator accepts (<see cref="IVideoGenerator.Capabilities"/>): its inputs besides the prompt and the sizes and frame counts it
/// takes. The default values of the options are in <see cref="VideoGenerationDefaults"/>.
/// </summary>
public sealed record VideoGenerationCapabilities
{
    /// <summary>Whether the model generates from a start image (<see cref="VideoGenerationRequest.Image"/>).</summary>
    public bool SupportsImage { get; init; }

    /// <summary>Whether the model generates only from a start image (no text-to-video).</summary>
    public bool RequiresImage { get; init; }

    /// <summary>Whether the model takes a last frame (<see cref="VideoGenerationRequest.LastImage"/>).</summary>
    public bool SupportsLastImage { get; init; }

    /// <summary>Width and height are multiples of this many pixels (other sizes are rounded down).</summary>
    public int SizeMultiple { get; init; } = 1;

    /// <summary>Frame counts are 1 + k · this (the VAE's temporal compression; other counts are rounded down).</summary>
    public int FrameStep { get; init; } = 1;
}
