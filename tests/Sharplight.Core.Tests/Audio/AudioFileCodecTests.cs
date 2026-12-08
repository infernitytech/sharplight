using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Xunit;

namespace Sharplight.Core.Tests.Audio;

/// <summary>The one public audio file path (<see cref="IAudioFileDecoder"/> / <see cref="IAudioFileEncoder"/> from <c>AddWavAudioCodecs</c>) and <see cref="AudioBuffer.ConvertTo"/> (#1084).</summary>
public sealed class AudioFileCodecTests
{
    [Theory]
    [InlineData(AudioEncodingFormat.WavPcm16, 16)]
    [InlineData(AudioEncodingFormat.WavPcm24, 24)]
    [InlineData(AudioEncodingFormat.WavPcm32, 32)]
    [InlineData(AudioEncodingFormat.WavFloat32, 32)]
    public void The_registered_wav_codecs_write_and_read_every_wav_format(AudioEncodingFormat format, int bits)
    {
        using var services = new ServiceCollection().AddWavAudioCodecs().BuildServiceProvider();
        var encoder = services.GetRequiredService<IAudioFileEncoder>();
        var decoder = services.GetRequiredService<IAudioFileDecoder>();
        var audio = new AudioBuffer(new[] { 0.25f, -0.5f, 0.75f, 0f }, 8000, 2);

        Assert.True(encoder.SupportsFormat(format));
        using var encoded = encoder.Encode(audio, new AudioEncodeOptions { Format = format });
        byte[] bytes = encoded.ToArray();
        Assert.Equal(bits, BitConverter.ToUInt16(bytes, 34));
        var read = decoder.Decode(bytes);
        Assert.Equal(2, read.Channels);
        Assert.Equal(audio.Samples.ToArray(), read.Samples.ToArray(), (a, b) => Math.Abs(a - b) < 1e-4f);
    }

    [Fact]
    public void The_wav_encoder_refuses_opus()
    {
        using var services = new ServiceCollection().AddWavAudioCodecs().BuildServiceProvider();
        var encoder = services.GetRequiredService<IAudioFileEncoder>();
        Assert.False(encoder.SupportsFormat(AudioEncodingFormat.OggOpus));
        Assert.Throws<NotSupportedException>(() => encoder.Encode(new AudioBuffer(new float[8], 8000), new AudioEncodeOptions { Format = AudioEncodingFormat.OggOpus }));
        Assert.Throws<NotSupportedException>(() => WavFile.Write(new MemoryStream(), new AudioBuffer(new float[8], 8000), AudioEncodingFormat.OggOpus));
    }

    [Fact]
    public void Converting_to_mono_averages_first_and_resamples_once()
    {
        var stereo = new AudioBuffer(Enumerable.Range(0, 2 * 4410).Select(i => MathF.Sin(i * 0.01f) * (i % 2 == 0 ? 1f : 0.5f)).ToArray(), 44100, 2);
        var mono = stereo.ConvertTo(16000, 1);
        Assert.Equal(1, mono.Channels);
        Assert.Equal(16000, mono.SampleRate);
        Assert.Equal(stereo.ToMono().Resample(16000).Samples.ToArray(), mono.Samples.ToArray());
        using var unchanged = mono.ConvertTo(16000, 1);
        Assert.Equal(mono.Samples.ToArray(), unchanged.Samples.ToArray());
        var back = mono.ConvertTo(16000, 2);
        Assert.Equal(2, back.Channels);
        Assert.Equal(mono.Samples.Span[5], back.Samples.Span[11]);
    }
}
