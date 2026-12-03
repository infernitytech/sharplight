namespace Sharplight.ImageGeneration;

/// <summary>Compositions of <see cref="IImageGenerator"/>s.</summary>
public static class ImageGeneratorExtensions
{
    extension(IImageGenerator generator)
    {
        /// <summary>
        /// This generator with a second one that finishes the denoising (the SDXL refiner after the SDXL base, as diffusers' <c>denoising_end</c>
        /// and <c>denoising_start</c>): this generator runs the schedule until <see cref="ImageGenerationOptions.RefinerStart"/>, hands its
        /// latents to the refiner, which runs the remaining steps of the same schedule on its own conditioning and decodes the image. Both must
        /// be latent-diffusion generators sharing the latent space (the same VAE latents); the refiner uses the request's prompts and the
        /// request's size, steps, guidance and sampler. The result does not own the two generators: dispose them, not it; it is cheap to create
        /// per request.
        /// </summary>
        /// <param name="refiner">The second stage; not this generator.</param>
        /// <returns>A generator that runs both stages per image.</returns>
        /// <exception cref="NotSupportedException">The generators are not latent-diffusion generators or do not share a latent space and schedule.</exception>
        public IImageGenerator WithRefiner(IImageGenerator refiner) => new RefinedImageGenerator(generator, refiner);
    }
}
