namespace Sharplight.Audio;

/// <summary>
/// The latent stage of a diffusion <see cref="IAudioGenerator"/>: the denoised latents before the autoencoder's decoder. A parity-test hook (latents are compared
/// with the reference pipeline's); reached by testing the client.
/// </summary>
internal interface IAudioLatentGenerator
{
    /// <summary>Denoises the latents of the audio (the autoencoder's decoder not applied).</summary>
    /// <param name="request">What to generate.</param>
    /// <param name="options">Steps, guidance and seed, or <see langword="null"/> for the model's defaults.</param>
    /// <param name="cancellationToken">Stops generation between steps.</param>
    /// <returns>The denoised latents.</returns>
    public Task<AudioLatents> GenerateLatentsAsync(AudioGenerationRequest request, AudioGenerationOptions? options = null, CancellationToken cancellationToken = default);
}
