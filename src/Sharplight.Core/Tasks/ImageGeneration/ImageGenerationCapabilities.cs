namespace Sharplight.ImageGeneration;

/// <summary>
/// What an image generator accepts beyond a prompt (<see cref="IImageGenerator.Capabilities"/>), for front ends that offer only what the
/// loaded model supports. The default values of the options are in <see cref="ImageGenerationDefaults"/>.
/// </summary>
public sealed record ImageGenerationCapabilities
{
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
}
