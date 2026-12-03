namespace Sharplight.VideoGeneration;

/// <summary>Per-request settings of <see cref="IVideoGenerator"/>; <see langword="null"/> values take the model's defaults (<see cref="VideoGenerationDefaults"/>).</summary>
public sealed record VideoGenerationOptions
{
    /// <summary>Output width in pixels (rounded down to the model's multiple), or <see langword="null"/> for the model's default.</summary>
    public int? Width { get; init; }

    /// <summary>Output height in pixels (rounded down to the model's multiple), or <see langword="null"/> for the model's default.</summary>
    public int? Height { get; init; }

    /// <summary>
    /// Number of frames, or <see langword="null"/> for the model's default. Causal video VAEs decode 1 + k·r frames (r the temporal
    /// compression, 4 for Wan); other counts are rounded down to the nearest such count.
    /// </summary>
    public int? Frames { get; init; }

    /// <summary>Playback rate of the result in frames per second, or <see langword="null"/> for the model's native rate (16 for Wan 2.1).</summary>
    public double? FramesPerSecond { get; init; }

    /// <summary>Number of denoising steps, or <see langword="null"/> for the model's default.</summary>
    public int? Steps { get; init; }

    /// <summary>Classifier-free guidance scale, or <see langword="null"/> for the model's default (1 or less: unguided, half the work).</summary>
    public float? GuidanceScale { get; init; }

    /// <summary>
    /// Guidance scale of the second (low-noise) expert of two-expert models (Wan 2.2 A14B), or <see langword="null"/> for the model's
    /// default; other models ignore it.
    /// </summary>
    public float? GuidanceScale2 { get; init; }

    /// <summary>
    /// CogVideoX's dynamic classifier-free guidance (the <c>use_dynamic_cfg</c> of its pipelines, recommended for CogVideoX-5B with the DPM
    /// sampler): step i of n uses 1 + s · (1 − cos(π ((n − i) / n)^5)) / 2 instead of the scale s, a ramp from 1 + s at the first step down to
    /// about 1 at the last. <see langword="null"/> takes the model's default (<see cref="VideoGenerationDefaults.DynamicGuidance"/>).
    /// </summary>
    /// <remarks>
    /// This is the original CogVideoX (SAT) schedule over the step index. diffusers' pipelines evaluate the formula at the timestep
    /// (<c>t.item()</c>) instead of the step index, which gives a scale that jumps between 1 and 1 + s from step to step; runs with it on
    /// therefore differ from diffusers'.
    /// </remarks>
    public bool? DynamicGuidance { get; init; }

    /// <summary>
    /// Whether the VAE decodes in overlapping spatial tiles (diffusers' <c>enable_tiling</c>) for models that offer them:
    /// <see langword="null"/> (the default) lets the pipeline decide (CogVideoX: only when the untiled decoder would not fit the device's
    /// memory; whole-video decoders with tiles: always), <see langword="true"/> forces tiles, <see langword="false"/> decodes the full frame.
    /// Tiles keep the decoder's memory independent of the frame size; the blended seams differ slightly from a full-frame decode.
    /// </summary>
    public bool? TiledDecode { get; init; }

    /// <summary>Seed of the initial noise; <see langword="null"/> picks one (reported in <see cref="VideoGenerationResult.Seed"/>).</summary>
    public long? Seed { get; init; }

    /// <summary>Sampler name (<see cref="ImageGeneration.Samplers"/>), or <see langword="null"/> for the model's default (<see cref="VideoGenerationDefaults.Sampler"/>).</summary>
    public string? Sampler { get; init; }

    /// <summary>
    /// Explicit initial noise instead of the seeded noise: unit Gaussian values in the model's latent layout [channels, latent frames,
    /// height / s, width / s]; used to reproduce another implementation's run exactly. Empty (the default) draws it from <see cref="Seed"/>.
    /// </summary>
    public ReadOnlyMemory<float> InitialNoise { get; init; }

    /// <summary>
    /// Every how many steps the streaming call attaches low-resolution preview frames of the current estimate to its update
    /// (<see cref="VideoGenerationUpdate.Preview"/> of the <see cref="VideoGenerationPhase.Denoising"/> updates); 0 (the default) for none. Previews are cheap (no VAE decode) and need a model that describes its
    /// latent colours.
    /// </summary>
    public int PreviewInterval { get; init; }

    /// <summary>The defaults.</summary>
    public static VideoGenerationOptions Default { get; } = new();
}
