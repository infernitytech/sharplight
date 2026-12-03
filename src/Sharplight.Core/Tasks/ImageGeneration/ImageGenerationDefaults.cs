namespace Sharplight.ImageGeneration;

/// <summary>
/// The values an image generator uses for the options a request leaves unset (<see cref="ImageGenerationOptions"/>): the model's native
/// size, its default number of steps, guidance scale and sampler. Distilled models (SDXL-Turbo, SDXL-Lightning, FLUX.1) differ from the usual
/// 25 steps with guidance 7.5, so a front end that shows these options reads them here; get it with
/// <see cref="IImageGenerator.Defaults"/>.
/// </summary>
/// <param name="Width">Native image width in pixels.</param>
/// <param name="Height">Native image height in pixels.</param>
/// <param name="Steps">Default number of denoising steps.</param>
/// <param name="GuidanceScale">Default classifier-free guidance scale (1 or less: unguided).</param>
/// <param name="Sampler">Default sampler (<see cref="Samplers"/> names).</param>
/// <param name="ClassifierFreeGuidance">
/// Whether the guidance scale runs classifier-free guidance; false for guidance-distilled models (FLUX.1-dev: the scale is a denoiser
/// input, best left at the default) and models without guidance (FLUX.1-schnell).
/// </param>
/// <param name="ReferenceImages">
/// How many reference images the model edits (<see cref="ImageGenerationRequest.ReferenceImages"/>; FLUX.1 Kontext 1, FLUX.2 up to 10), or 0
/// for models that do not edit.
/// </param>
/// <param name="ImageGuidanceScale">
/// The default <see cref="ImageGenerationOptions.ImageGuidanceScale"/> of InstructPix2Pix-style models, which edit the request's
/// <see cref="ImageGenerationRequest.Image"/> by an instruction; 0 for models without it.
/// </param>
/// <param name="AestheticScore">
/// The default <see cref="ImageGenerationOptions.AestheticScore"/> of models conditioned on an aesthetic score (the SDXL refiner, typically
/// the second stage of <see cref="ImageGenerationOptions.Refiner"/>); 0 for models without it.
/// </param>
/// <param name="TinyAutoencoder">
/// Whether the model has a tiny autoencoder (TAESD) for previews and <see cref="ImageGenerationOptions.TinyAutoencoder"/>.
/// </param>
/// <param name="ControlNet">Whether the model has a ControlNet, which takes <see cref="ImageGenerationRequest.ControlImage"/>.</param>
public sealed record ImageGenerationDefaults(int Width, int Height, int Steps, float GuidanceScale, string Sampler, bool ClassifierFreeGuidance = true,
    int ReferenceImages = 0, float ImageGuidanceScale = 0f, float AestheticScore = 0f, bool TinyAutoencoder = false, bool ControlNet = false)
{
    /// <summary>
    /// How many ControlNets the model has loaded (roles <c>controlnet</c>, <c>controlnet:2</c>, ...): condition k of
    /// <see cref="ImageGenerationRequest.Controls"/> runs ControlNet k; 0 without a ControlNet.
    /// </summary>
    public int ControlNets { get; init; }

    /// <summary>
    /// The control modes of each loaded ControlNet (<see cref="ImageGenerationOptions.ControlMode"/>; 0 for single-mode ControlNets), empty
    /// without FLUX ControlNets.
    /// </summary>
    public IReadOnlyList<int> ControlModes { get; init; } = [];

    /// <summary>
    /// Whether the loaded ControlNet is an inpainting ControlNet (alimama-creative/SD3-Controlnet-Inpainting: its condition carries a mask
    /// channel): it takes the request's <see cref="ImageGenerationRequest.Image"/> and <see cref="ImageGenerationRequest.Mask"/> (white:
    /// regenerate) as its condition and the run starts from noise; a <see cref="ImageGenerationRequest.ControlImage"/> or
    /// <see cref="ImageGenerationRequest.Controls"/> is refused. A front end offers the image and mask inputs for it instead of a control image.
    /// </summary>
    public bool InpaintingControlNet { get; init; }
}
