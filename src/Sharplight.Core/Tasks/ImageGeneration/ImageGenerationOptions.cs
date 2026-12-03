namespace Sharplight.ImageGeneration;

/// <summary>Per-request settings of <see cref="IImageGenerator"/>; <see langword="null"/> values take the model's defaults (<see cref="ImageGenerationDefaults"/>).</summary>
public sealed record ImageGenerationOptions
{
    /// <summary>Output width in pixels, or <see langword="null"/> for the model's native size.</summary>
    public int? Width { get; init; }

    /// <summary>Output height in pixels, or <see langword="null"/> for the model's native size.</summary>
    public int? Height { get; init; }

    /// <summary>Number of denoising steps, or <see langword="null"/> for the model's default.</summary>
    public int? Steps { get; init; }

    /// <summary>Classifier-free guidance scale, or <see langword="null"/> for the model's default (distilled models ignore it).</summary>
    public float? GuidanceScale { get; init; }

    /// <summary>
    /// For InstructPix2Pix-style models (<see cref="ImageGenerationCapabilities.SupportsImageGuidance"/>): how strongly the output follows
    /// <see cref="ImageGenerationRequest.Image"/> (1: not at all, higher: closer), or <see langword="null"/> for the model's default.
    /// </summary>
    public float? ImageGuidanceScale { get; init; }

    /// <summary>Seed of the initial noise; <see langword="null"/> picks one (reported in <see cref="ImageGenerationResult.Seed"/>).</summary>
    public long? Seed { get; init; }

    /// <summary>Number of images to generate.</summary>
    public int Count { get; init; } = 1;

    /// <summary>Sampler name (<see cref="Samplers"/>), or <see langword="null"/> for the model's default (<see cref="ImageGenerationDefaults.Sampler"/>).</summary>
    public string? Sampler { get; init; }

    /// <summary>
    /// Explicit initial noise instead of the seeded noise: unit Gaussian values of all images, image after image, each in the model's
    /// latent layout (for the latent-diffusion pipeline [channels, height / 8, width / 8]); used to reproduce another implementation's
    /// run exactly. Empty (the default) draws the noise from <see cref="Seed"/>. Not copied: keep the buffer unchanged while the request runs.
    /// </summary>
    public ReadOnlyMemory<float> InitialNoise { get; init; }

    /// <summary>
    /// Every how many steps the streaming call attaches a low-resolution preview of the current estimate to its update
    /// (<see cref="ImageGenerationUpdate.Preview"/>); 0 (the default) for none. Previews are cheap: decoded by the model's tiny autoencoder
    /// (TAESD) at full size when it has one, otherwise the latent colours at latent resolution (no VAE decode; needs a model that describes them).
    /// </summary>
    public int PreviewInterval { get; init; }

    /// <summary>
    /// For models conditioned on an aesthetic score (<see cref="ImageGenerationCapabilities.SupportsAestheticScore"/>: the SDXL refiner): the score
    /// the prompt's row asks for, or <see langword="null"/> for the model's default (<see cref="ImageGenerationDefaults.AestheticScore"/>, 6).
    /// </summary>
    public float? AestheticScore { get; init; }

    /// <summary>
    /// For models conditioned on an aesthetic score: the score of the negative prompt's row, or <see langword="null"/> for the model's
    /// default (2.5).
    /// </summary>
    public float? NegativeAestheticScore { get; init; }

    /// <summary>
    /// For a generator with a refiner (<see cref="ImageGeneratorExtensions"/>, <c>WithRefiner</c>): the fraction of the noise schedule (of the
    /// training timesteps, as diffusers' <c>denoising_end</c>) after which the refiner takes over, in (0, 1), or <see langword="null"/> for
    /// <see cref="DefaultRefinerStart"/>. Generators without a refiner ignore it.
    /// </summary>
    public float? RefinerStart { get; init; }

    /// <summary>The default <see cref="RefinerStart"/>.</summary>
    public const float DefaultRefinerStart = 0.8f;

    /// <summary>
    /// Whether to decode the image (and encode an input image) with the model's tiny autoencoder (TAESD, loaded as its <c>tiny-vae</c>
    /// auxiliary source; <see cref="ImageGenerationCapabilities.SupportsTinyAutoencoder"/>) instead of its VAE: a fraction of the VAE's time and
    /// memory, at a visibly lower fidelity (fine detail and text). Previews (<see cref="PreviewInterval"/>) use the tiny autoencoder whenever the
    /// model has one, regardless of this option.
    /// </summary>
    public bool TinyAutoencoder { get; init; }

    /// <summary>The defaults.</summary>
    public static ImageGenerationOptions Default { get; } = new();
}
