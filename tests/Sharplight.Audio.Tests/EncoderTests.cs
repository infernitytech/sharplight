namespace Sharplight.Audio.Tests;

public sealed class EncoderTests
{
    private readonly NativeAudioFileEncoder _encoder = new();
    private readonly NativeAudioFileDecoder _decoder = new();

    [Fact]
    public void Float32WavRoundTripIsExact()
    {
        Assert.SkipUnless(Native.NativeAudioLibrary.IsAvailable, "native library not built");
        var audio = new AudioBuffer(TestSignals.Tone(22050, 2, 5000), 22050, 2);
        using var encoded = _encoder.Encode(audio, new AudioEncodeOptions { Format = AudioEncodingFormat.WavFloat32 });
        byte[] bytes = encoded.ToArray();
        AudioBuffer decoded = _decoder.Decode(bytes);
        Assert.Equal(audio.Samples, decoded.Samples);
        Assert.Equal(22050, decoded.SampleRate);

        // The managed WavFile reads the native encoder's output too.
        using var stream = new MemoryStream(bytes);
        Assert.Equal(audio.Samples, WavFile.Read(stream).Samples);
    }

    [Theory]
    [InlineData(AudioEncodingFormat.WavPcm16, 85)]
    [InlineData(AudioEncodingFormat.WavPcm24, 130)]
    public void IntegerWavRoundTripIsClose(AudioEncodingFormat format, double minimumSnr)
    {
        Assert.SkipUnless(Native.NativeAudioLibrary.IsAvailable, "native library not built");
        var audio = new AudioBuffer(TestSignals.Tone(16000, 1, 4000), 16000, 1);
        using var encoded = _encoder.Encode(audio, new AudioEncodeOptions { Format = format });
        AudioBuffer decoded = _decoder.Decode(encoded.Memory);
        Assert.True(TestSignals.SnrDb(audio.Samples.Span, decoded.Samples.Span) >= minimumSnr);
    }

    [Theory]
    [InlineData(AudioEncodingFormat.WavPcm16)]
    [InlineData(AudioEncodingFormat.WavPcm24)]
    [InlineData(AudioEncodingFormat.WavPcm32)]
    [InlineData(AudioEncodingFormat.WavFloat32)]
    public void NativeWavIsByteIdenticalToTheManagedWriter(AudioEncodingFormat format)
    {
        Assert.SkipUnless(Native.NativeAudioLibrary.IsAvailable, "native library not built");
        float[] tone = TestSignals.Tone(16000, 2, 3000);
        float[] edges = [1f, -1f, 1.5f, -1.5f, 0.99999f, -0.99999f, 0.5f / 32768f, 1.5f / 32768f, 2.5f / 32768f, -0.5f / 32768f, -1.5f / 32768f, 0f];
        var audio = new AudioBuffer(tone.Concat(edges).ToArray(), 16000, 2);
        using var managed = new MemoryStream();
        WavFile.Write(managed, audio, format);
        using var actual = _encoder.Encode(audio, new AudioEncodeOptions { Format = format });
        Assert.Equal(managed.ToArray(), actual.ToArray());

        // The IBufferWriter overload appends the same bytes after what the destination already holds.
        using var writer = new PooledBufferWriter<byte>();
        writer.GetSpan(3)[..3].Fill(7);
        writer.Advance(3);
        _encoder.Encode(audio, writer, new AudioEncodeOptions { Format = format });
        Assert.Equal([7, 7, 7, .. managed.ToArray()], writer.WrittenSpan.ToArray());
    }

    [Theory]
    [InlineData(48000, 2)]
    [InlineData(48000, 1)]
    [InlineData(16000, 1)]
    [InlineData(44100, 2)]
    public void OpusRoundTripKeepsTheSignal(int rate, int channels)
    {
        Assert.SkipUnless(Native.NativeAudioLibrary.IsAvailable, "native library not built");
        var audio = new AudioBuffer(TestSignals.Tone(rate, channels, rate), rate, channels);
        using var encoded = _encoder.Encode(audio, new AudioEncodeOptions { Format = AudioEncodingFormat.OggOpus, BitrateKilobitsPerSecond = 96 });
        byte[] bytes = encoded.ToArray();
        Assert.True(bytes.Length is > 1000 and < 60000);
        Assert.Equal("OggS", System.Text.Encoding.ASCII.GetString(bytes, 0, 4));

        AudioBuffer decoded = _decoder.Decode(bytes);
        Assert.Equal(channels, decoded.Channels);
        Assert.Equal(rate == 44100 ? 48000 : rate == 16000 ? 48000 : rate, decoded.SampleRate);
        AudioBuffer expected = audio.SampleRate == decoded.SampleRate ? audio : audio.Resample(decoded.SampleRate);
        Assert.Equal(expected.FrameCount, decoded.FrameCount);
        double snr = TestSignals.SnrDb(expected.Samples.Span, decoded.Samples.Span);
        Assert.True(snr > 10, $"SNR {snr:F1} dB");
    }

    [Fact]
    public void OpusFileSaveAndReadBack()
    {
        Assert.SkipUnless(Native.NativeAudioLibrary.IsAvailable, "native library not built");
        string path = Path.Combine(Path.GetTempPath(), $"sl-test-{Guid.NewGuid():N}.opus");
        try
        {
            var audio = new AudioBuffer(TestSignals.Tone(48000, 1, 24000), 48000, 1);
            _encoder.Save(audio, path, new AudioEncodeOptions { Format = AudioEncodingFormat.OggOpus });
            using IAudioReader reader = _decoder.OpenReader(path);
            Assert.Equal("opus", reader.Info.Codec);
            Assert.Equal(24000, reader.Info.TotalFrames);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void RejectsUnsupportedConfigurations()
    {
        Assert.SkipUnless(Native.NativeAudioLibrary.IsAvailable, "native library not built");
        var surround = new AudioBuffer(new float[480 * 3], 48000, 3);
        Assert.Throws<NotSupportedException>(() => _encoder.Encode(surround, new AudioEncodeOptions { Format = AudioEncodingFormat.OggOpus }));
    }

    [Fact]
    public void ConvertToMixesChannelsAndRates()
    {
        var mono = new AudioBuffer(new float[] { 0.1f, 0.2f, 0.3f }, 16000, 1);
        AudioBuffer stereo = mono.ConvertTo(16000, 2);
        Assert.Equal([0.1f, 0.1f, 0.2f, 0.2f, 0.3f, 0.3f], stereo.Samples.ToArray());
        Assert.Equal([0.1f, 0.2f, 0.3f], stereo.ConvertTo(16000, 1).Samples.ToArray(), new LooseComparer());
        using var unchanged = mono.ConvertTo(16000, 1);
        Assert.NotSame(mono, unchanged);
        Assert.False(unchanged.IsPooled);
    }

    private sealed class LooseComparer : IEqualityComparer<float>
    {
        public bool Equals(float x, float y) => Math.Abs(x - y) < 1e-6f;

        public int GetHashCode(float obj) => 0;
    }
}
