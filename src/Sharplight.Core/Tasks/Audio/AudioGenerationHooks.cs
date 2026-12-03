namespace Sharplight.Audio;

/// <summary>The parity-test stages of the audio and music generators (<see cref="IAudioLatentGenerator"/>, <see cref="IMusicCodeGenerator"/>), callable on the public client types.</summary>
internal static class AudioGenerationHooks
{
    extension(IAudioGenerator generator)
    {
        /// <summary>Denoises the latents of the audio (<see cref="IAudioLatentGenerator.GenerateLatentsAsync"/>).</summary>
        /// <param name="request">What to generate.</param>
        /// <param name="options">Steps, guidance and seed, or <see langword="null"/> for the model's defaults.</param>
        /// <param name="cancellationToken">Stops generation between steps.</param>
        /// <exception cref="NotSupportedException">The generator has no latent stage.</exception>
        public Task<AudioLatents> GenerateLatentsAsync(AudioGenerationRequest request, AudioGenerationOptions? options = null, CancellationToken cancellationToken = default)
            => (generator as IAudioLatentGenerator ?? throw new NotSupportedException($"{generator.GetType().Name} has no latent stage."))
                .GenerateLatentsAsync(request, options, cancellationToken);
    }

    extension(IMusicGenerator generator)
    {
        /// <summary>Generates the codec codes of the music (<see cref="IMusicCodeGenerator.GenerateCodesAsync"/>).</summary>
        /// <param name="request">What to generate.</param>
        /// <param name="options">Guidance, sampling and seed, or <see langword="null"/> for the model's defaults.</param>
        /// <param name="cancellationToken">Stops generation between steps.</param>
        /// <exception cref="NotSupportedException">The generator has no codec stage.</exception>
        public Task<CodecCodes> GenerateCodesAsync(MusicGenerationRequest request, MusicGenerationOptions? options = null, CancellationToken cancellationToken = default)
            => (generator as IMusicCodeGenerator ?? throw new NotSupportedException($"{generator.GetType().Name} has no codec stage."))
                .GenerateCodesAsync(request, options, cancellationToken);
    }
}
