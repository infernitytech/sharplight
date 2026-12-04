using Microsoft.Extensions.DependencyInjection;

namespace Sharplight.Audio.Tests;

public sealed class RegistrationTests
{
    [Fact]
    public void AddSharplightAudioReplacesTheWavFallback()
    {
        var services = new ServiceCollection();
        services.AddWavAudioCodecs();
        services.AddSharplightAudio(o => o.UseNullBackend = true);
        services.AddSharplightAudio();
        using ServiceProvider provider = services.BuildServiceProvider();

        if (Native.NativeAudioLibrary.IsAvailable)
        {
            Assert.IsType<NativeAudioFileDecoder>(provider.GetRequiredService<IAudioFileDecoder>());
            Assert.IsType<NativeAudioFileEncoder>(provider.GetRequiredService<IAudioFileEncoder>());
        }
        else
        {
            Assert.IsType<WavAudioFileDecoder>(provider.GetRequiredService<IAudioFileDecoder>());
        }

        Assert.Single(services, d => d.ServiceType == typeof(IAudioFileDecoder));
        Assert.Same(provider.GetRequiredService<IAudioDeviceProvider>(), provider.GetRequiredService<IAudioDeviceProvider>());
        Assert.IsType<NativeAudioDeviceProvider>(provider.GetRequiredService<IAudioDeviceProvider>());
    }

    [Fact]
    public void WavFallbackWorksWithoutNativeLibrary()
    {
        var services = new ServiceCollection();
        services.AddWavAudioCodecs();
        using ServiceProvider provider = services.BuildServiceProvider();
        var audio = new AudioBuffer(new float[] { 0f, 0.5f, -0.5f, 0.25f }, 8000, 1);
        IAudioFileEncoder encoder = provider.GetRequiredService<IAudioFileEncoder>();
        Assert.False(encoder.SupportsFormat(AudioEncodingFormat.OggOpus));
        using var encoded = encoder.Encode(audio, new AudioEncodeOptions { Format = AudioEncodingFormat.WavFloat32 });
        AudioBuffer decoded = provider.GetRequiredService<IAudioFileDecoder>().Decode(encoded.Memory);
        Assert.Equal(audio.Samples, decoded.Samples);
        Assert.Throws<NotSupportedException>(() => encoder.Encode(audio, new AudioEncodeOptions { Format = AudioEncodingFormat.OggOpus }));
    }
}
