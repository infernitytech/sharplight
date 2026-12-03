using Microsoft.Extensions.DependencyInjection.Extensions;
using Sharplight.Audio;
using Sharplight.Audio.Native;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>Registers the native audio services of Sharplight.Audio.</summary>
public static class NativeAudioServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Adds <see cref="IAudioFileDecoder"/> (WAV, FLAC, MP3, Ogg Vorbis, Ogg Opus), <see cref="IAudioFileEncoder"/> (WAV, Ogg Opus) and
        /// <see cref="IAudioDeviceProvider"/> (playback and capture) over the native library. When the native library cannot be loaded on
        /// this platform, the decoder and encoder fall back to the built-in WAV implementations and the device provider reports
        /// <see cref="IAudioDeviceProvider.IsAvailable"/> false. Replaces the services of <c>AddWavAudioCodecs()</c>; idempotent.
        /// </summary>
        /// <param name="configure">Optional settings of the device provider.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightAudio(Action<NativeAudioDeviceOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(services);
            services.AddOptions();
            if (configure is not null)
            {
                services.Configure(configure);
            }

            services.AddWavAudioCodecs();
            if (!services.Any(d => d.ServiceType == typeof(NativeAudioRegistration)))
            {
                services.TryAddSingleton<NativeAudioRegistration>();
                services.RemoveAll<IAudioFileDecoder>();
                services.RemoveAll<IAudioFileEncoder>();
                services.TryAddSingleton<IAudioFileDecoder>(_ => NativeAudioLibrary.IsAvailable ? new NativeAudioFileDecoder() : new WavAudioFileDecoder());
                services.TryAddSingleton<IAudioFileEncoder>(_ => NativeAudioLibrary.IsAvailable ? new NativeAudioFileEncoder() : new WavAudioFileEncoder());
            }

            services.TryAddSingleton<NativeAudioDeviceProvider>();
            services.TryAddSingleton<IAudioDeviceProvider>(provider => provider.GetRequiredService<NativeAudioDeviceProvider>());
            return services;
        }
    }
}
