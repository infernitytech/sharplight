namespace Sharplight.ImageGeneration;

/// <summary>
/// What an image generator accepts beyond a prompt (<see cref="IImageGenerator.Capabilities"/>), for front ends that offer only what the
/// loaded model supports. The default values of the options are in <see cref="ImageGenerationDefaults"/>.
/// </summary>
public sealed record ImageGenerationCapabilities
{
    /// <summary>
    /// What a requested width and height (<see cref="ImageGenerationOptions.Width"/> / <see cref="ImageGenerationOptions.Height"/>) must be a
    /// multiple of, in pixels: 64 for Stable Diffusion 1.5 / 2.x, 32 for SDXL, 16 for FLUX, SD3 and the other transformer models (the VAE's
    /// downscale times the patch size or the UNet's downsampling). A generation at another size fails with an <see cref="ArgumentException"/>;
    /// front ends round or refuse sizes by it first. 0 when the generator does not know its rule.
    /// </summary>
    public int SizeMultiple { get; init; }

    /// <summary>
    /// Whether the guidance scale runs classifier-free guidance; false for guidance-distilled models (FLUX.1-dev: the scale is a denoiser
    /// input, best left at the default) and models without guidance (FLUX.1-schnell).
    /// </summary>
    public bool SupportsClassifierFreeGuidance { get; init; }

    /// <summary>
    /// How many reference images the model edits (<see cref="ImageGenerationRequest.ReferenceImages"/>; FLUX.1 Kontext 1, FLUX.2 up to 10), or 0
    /// for models that do not edit.
    /// </summary>
    public int MaxReferenceImages { get; init; }

    /// <summary>
    /// Whether the model is an InstructPix2Pix-style editor that takes <see cref="ImageGenerationOptions.ImageGuidanceScale"/>: it edits the
    /// request's <see cref="ImageGenerationRequest.Image"/> by an instruction.
    /// </summary>
    public bool SupportsImageGuidance { get; init; }

    /// <summary>
    /// Whether the model is conditioned on an aesthetic score (<see cref="ImageGenerationOptions.AestheticScore"/>; the SDXL refiner, typically the
    /// second stage of a generator with a refiner, <see cref="ImageGeneratorExtensions"/>).
    /// </summary>
    public bool SupportsAestheticScore { get; init; }

    /// <summary>
    /// Whether the model has a tiny autoencoder (TAESD) for decoded previews and <see cref="ImageGenerationOptions.TinyAutoencoder"/>.
    /// </summary>
    public bool SupportsTinyAutoencoder { get; init; }

    /// <summary>Whether the model has a ControlNet, which takes the control images of <see cref="ImageGenerationRequest.Controls"/>.</summary>
    public bool SupportsControl { get; init; }

    /// <summary>
    /// How many ControlNets the model has loaded (roles <c>controlnet</c>, <c>controlnet:2</c>, ...): condition k of
    /// <see cref="ImageGenerationRequest.Controls"/> runs ControlNet k; 0 without a ControlNet.
    /// </summary>
    public int ControlNets { get; init; }

    /// <summary>
    /// The control modes of each loaded ControlNet (<see cref="ControlCondition.Mode"/>; 0 for single-mode ControlNets), empty without FLUX
    /// ControlNets.
    /// </summary>
    public IReadOnlyList<int> ControlModes { get; init; } = [];

    /// <summary>
    /// Whether the loaded ControlNet is an inpainting ControlNet (alimama-creative/SD3-Controlnet-Inpainting: its condition carries a mask
    /// channel): it takes the request's <see cref="ImageGenerationRequest.Image"/> and <see cref="ImageGenerationRequest.Mask"/> (white:
    /// regenerate) as its condition and the run starts from noise. A control image is refused; one <see cref="ControlCondition"/> that repeats
    /// the request's <see cref="ImageGenerationRequest.Image"/> (the same instance) sets the ControlNet's scale and step range. A front end
    /// offers the image and mask inputs for it instead of a control image.
    /// </summary>
    public bool SupportsInpaintingControl { get; init; }

    /// <summary>
    /// Whether the loaded ControlNet takes VAE latents of its control image and is not an inpainting ControlNet (SD3 / SD3.5 and FLUX.1 latent
    /// ControlNets), so <see cref="ControlCondition.Encoding"/> applies; false without a ControlNet and for ControlNets that take pixels (UNet,
    /// XLabs). The engine can't tell which encoding a ControlNet was trained with (stabilityai/stable-diffusion-3.5-large-controlnet-canny wants
    /// <see cref="ControlImageEncoding.HalfByteRange"/>, its depth and blur siblings have the same config and want the default): a front end
    /// offers the choice and may pick a default from the ControlNet's name or catalog entry.
    /// </summary>
    public bool SupportsControlImageEncoding { get; init; }
}
