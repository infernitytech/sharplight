using Microsoft.Extensions.DependencyInjection.Extensions;
using Sharplight;
using Sharplight.Audio;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>Registers the built-in audio services (WAV only). The <c>Sharplight.Audio</c> package replaces them with native implementations.</summary>
public static class AudioServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Adds the WAV-only <see cref="IAudioFileDecoder"/> and <see cref="IAudioFileEncoder"/> unless an implementation is already registered
        /// (for example by <c>services.AddSharplightAudio()</c>, which replaces them with native codecs). Idempotent;
        /// <c>AddSharplightTasks()</c> calls it.
        /// </summary>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddWavAudioCodecs()
        {
            ArgumentNullException.ThrowIfNull(services);
            services.TryAddSingleton<IAudioFileDecoder>(provider => new WavAudioFileDecoder(provider.GetService<BufferPool>()));
            services.TryAddSingleton<IAudioFileEncoder>(provider => new WavAudioFileEncoder(provider.GetService<BufferPool>()));
            return services;
        }
    }
}
