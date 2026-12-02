using Sharplight.Audio;

namespace Sharplight.AudioModels.Tests;

/// <summary>
/// EnCodec 48 kHz (#864: stereo, time group norms, 1 s chunks with 1 % overlap and per-chunk scales) against transformers' EncodecModel on a synthetic
/// stereo clip of six chunks (references from tools/audio-reference/reference_encodec.py).
/// </summary>
public class Encodec48kTests
{
    private const string Model = "encodec_48khz";

    [Theory]
    [InlineData(false, 2, "3")]
    [InlineData(true, 2, "3")]
    [InlineData(false, 4, "6")]
    [InlineData(true, 4, "6")]
    [InlineData(false, 16, "24")]
    [InlineData(true, 16, "24")]
    public async Task Codes_scales_and_audio_match_the_reference(bool gpu, int codebooks, string bandwidth)
    {
        AudioModels.Require(AudioModels.Model(Model), AudioModels.Reference("encodec48_in.f32"));
        using var model = AudioModels.Load(AudioModels.Open(gpu), AudioModels.Model(Model));
        using var codec = AudioModels.Client<IAudioCodec>(model);
        Assert.Equal(48000, codec.SampleRate);
        Assert.Equal(2, codec.Channels);
        Assert.Equal(320, codec.SamplesPerFrame);
        Assert.Equal(16, codec.CodebookCount);
        Assert.Equal(4, codec.DefaultCodebooks);
        var input = new AudioBuffer(AudioModels.Floats("encodec48_in.f32"), 48000, 2);

        var codes = await codec.EncodeAsync(input, new AudioCodecOptions { Codebooks = codebooks });
        var expected = AudioModels.Ints($"encodec48_codes_{bandwidth}.i32");
        var scales = AudioModels.Floats($"encodec48_scales_{bandwidth}.f32");
        Assert.Equal(expected.Length, codes.Values.Length);
        Assert.Equal(scales.Length, codes.Scales.Length);
        for (int c = 0; c < scales.Length; c++)
        {
            Assert.True(Math.Abs(codes.Scales.Span[c] - scales[c]) <= 1e-5 * scales[c], $"scale {c}: {codes.Scales.Span[c]} vs {scales[c]}");
        }

        int wrong = expected.Where((v, i) => v != codes.Values.Span[i]).Count();

        // Deep residual stages choose between entries whose distances differ by less than the float rounding of the matrix product: allow 0.2 % there.
        int allowed = codebooks > 4 ? expected.Length / 500 : 0;
        ParityReport.Write($"encodec 48 kHz {AudioModels.Provider(gpu)} {codebooks} codebooks: {wrong} of {expected.Length} codes differ");
        Assert.True(wrong <= allowed, $"{wrong} of {expected.Length} codes differ");

        // The decoder alone, from the reference codes and scales.
        var reference = AudioModels.Floats($"encodec48_dec_{bandwidth}.f32");
        var decoded = await codec.DecodeAsync(new CodecCodes(codebooks, expected.Length / codebooks, expected, scales));
        Assert.Equal(2, decoded.Channels);
        Assert.Equal(reference.Length, decoded.Samples.Length);
        double error = AudioModels.RelativeRms(decoded.Samples.Span, reference);
        ParityReport.Write($"encodec 48 kHz {AudioModels.Provider(gpu)} {codebooks} codebooks: decoded audio relative RMS {error:E2}");
        Assert.True(error < 1e-3, $"relative RMS {error}");
    }

    [Fact]
    public async Task Mono_input_is_encoded_as_both_channels_and_scales_must_match_the_chunks()
    {
        AudioModels.Require(AudioModels.Model(Model), AudioModels.Reference("encodec48_in.f32"));
        using var model = AudioModels.Load(AudioModels.Open(gpu: false), AudioModels.Model(Model));
        using var codec = AudioModels.Client<IAudioCodec>(model);
        var stereo = new AudioBuffer(AudioModels.Floats("encodec48_in.f32"), 48000, 2);
        var left = new float[stereo.FrameCount];
        var both = new float[stereo.Samples.Length];
        for (int t = 0; t < left.Length; t++)
        {
            left[t] = stereo.Samples.Span[2 * t];
            both[2 * t] = both[(2 * t) + 1] = left[t];
        }

        // 1.5 chunks of mono audio: two chunks, the second shorter; a mono buffer gives the codes of the same signal in both channels.
        int length = 72000;
        var fromMono = await codec.EncodeAsync(new AudioBuffer(left.AsMemory(0, length), 48000));
        var fromStereo = await codec.EncodeAsync(new AudioBuffer(both.AsMemory(0, 2 * length), 48000, 2));
        Assert.Equal(2, fromMono.Scales.Length);
        Assert.Equal(fromStereo.Values.ToArray(), fromMono.Values.ToArray());
        Assert.Equal(150 + ((length - 47520 + 319) / 320), fromMono.Frames);
        var decoded = await codec.DecodeAsync(fromMono);
        Assert.Equal(47520 + ((fromMono.Frames - 150) * 320), decoded.FrameCount);

        await Assert.ThrowsAsync<ArgumentException>(() => codec.DecodeAsync(new CodecCodes(fromMono.Codebooks, fromMono.Frames, fromMono.Values, new float[] { 1f })));
    }
}
