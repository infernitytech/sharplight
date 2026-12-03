namespace Sharplight.ImageGeneration;

/// <summary>
/// The values an image generator uses for the options a request leaves unset (<see cref="ImageGenerationOptions"/>): the model's native
/// size, its default number of steps, guidance scale and sampler. Distilled models (SDXL-Turbo, SDXL-Lightning, FLUX.1) differ from the usual
/// 25 steps with guidance 7.5, so a front end that shows these options reads them here; get it with
/// <see cref="IImageGenerator.Defaults"/>. What the model accepts is in <see cref="ImageGenerationCapabilities"/>.
/// </summary>
/// <param name="Width">Native image width in pixels.</param>
/// <param name="Height">Native image height in pixels.</param>
/// <param name="Steps">Default number of denoising steps.</param>
/// <param name="GuidanceScale">Default classifier-free guidance scale (1 or less: unguided).</param>
/// <param name="Sampler">Default sampler (<see cref="Samplers"/> names).</param>
/// <param name="ImageGuidanceScale">
/// The default <see cref="ImageGenerationOptions.ImageGuidanceScale"/> of InstructPix2Pix-style models
/// (<see cref="ImageGenerationCapabilities.SupportsImageGuidance"/>); 0 for models without it.
/// </param>
/// <param name="AestheticScore">
/// The default <see cref="ImageGenerationOptions.AestheticScore"/> of models conditioned on an aesthetic score
/// (<see cref="ImageGenerationCapabilities.SupportsAestheticScore"/>: the SDXL refiner); 0 for models without it.
/// </param>
public sealed record ImageGenerationDefaults(int Width, int Height, int Steps, float GuidanceScale, string Sampler, float ImageGuidanceScale = 0f,
    float AestheticScore = 0f);
