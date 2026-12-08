namespace Sharplight.VideoGeneration;

/// <summary>
/// What a video generator accepts (<see cref="IVideoGenerator.Capabilities"/>): its inputs besides the prompt (keyframes, reference media), whether
/// it generates sound, and the sizes and frame counts it takes. The default values of the options are in <see cref="VideoGenerationDefaults"/>.
/// </summary>
public sealed record VideoGenerationCapabilities
{
    /// <summary>Whether the model generates from a start image (<see cref="VideoGenerationRequest.Image"/>).</summary>
    public bool SupportsImage { get; init; }

    /// <summary>Whether the model generates only from a start image (no text-to-video).</summary>
    public bool RequiresImage { get; init; }

    /// <summary>Whether the model takes a last frame (<see cref="VideoGenerationRequest.LastImage"/>).</summary>
    public bool SupportsLastImage { get; init; }

    /// <summary>
    /// Whether a last frame works without a start image (models that take a first and a last keyframe independently); otherwise
    /// <see cref="VideoGenerationRequest.LastImage"/> needs <see cref="VideoGenerationRequest.Image"/>.
    /// </summary>
    public bool SupportsLastImageAlone { get; init; }

    /// <summary>The most reference media of all kinds a request may carry (<see cref="VideoGenerationRequest.References"/>); 0 when the model takes none.</summary>
    public int MaxReferences { get; init; }

    /// <summary>The most reference pictures of a request (<see cref="VideoReferenceKind.Image"/>).</summary>
    public int MaxReferenceImages { get; init; }

    /// <summary>The most reference videos of a request (<see cref="VideoReferenceKind.Video"/>).</summary>
    public int MaxReferenceVideos { get; init; }

    /// <summary>The most reference audio clips of a request (<see cref="VideoReferenceKind.Audio"/>).</summary>
    public int MaxReferenceAudio { get; init; }

    /// <summary>Whether the model generates a sound track with the video (<see cref="Video.VideoClip.Audio"/> of the result).</summary>
    public bool GeneratesAudio { get; init; }

    /// <summary>
    /// Whether the model uses classifier-free guidance (<see cref="VideoGenerationOptions.GuidanceScale"/> and
    /// <see cref="VideoGenerationRequest.NegativePrompt"/>); <see langword="false"/> for guidance-distilled models, which ignore both.
    /// </summary>
    public bool UsesGuidance { get; init; } = true;

    /// <summary>
    /// Whether the model runs only with its default sampler (<see cref="VideoGenerationDefaults.Sampler"/>): another
    /// <see cref="VideoGenerationOptions.Sampler"/> is refused.
    /// </summary>
    public bool FixedSampler { get; init; }

    /// <summary>Width and height are multiples of this many pixels (other sizes are rounded down).</summary>
    public int SizeMultiple { get; init; } = 1;

    /// <summary>
    /// Frame counts are <see cref="FrameBase"/> + k · this (the VAE's temporal compression; other counts are rounded to one the model
    /// takes: down for most models, up for models whose VAE decodes whole chunks).
    /// </summary>
    public int FrameStep { get; init; } = 1;

    /// <summary>The smallest frame count the model generates (see <see cref="FrameStep"/>).</summary>
    public int FrameBase { get; init; } = 1;
}
