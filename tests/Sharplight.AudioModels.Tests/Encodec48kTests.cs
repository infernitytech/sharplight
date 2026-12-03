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

        var codes = await codec.EncodeAsync(input, new AudioCodecOptions { Codebooks = codebooks }, TestContext.Current.CancellationToken);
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
        var decoded = await codec.DecodeAsync(new CodecCodes(codebooks, expected.Length / codebooks, expected, scales), TestContext.Current.CancellationToken);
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
        var fromMono = await codec.EncodeAsync(new AudioBuffer(left.AsMemory(0, length), 48000), cancellationToken: TestContext.Current.CancellationToken);
        var fromStereo = await codec.EncodeAsync(new AudioBuffer(both.AsMemory(0, 2 * length), 48000, 2), cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(2, fromMono.Scales.Length);
        Assert.Equal(fromStereo.Values.ToArray(), fromMono.Values.ToArray());
        Assert.Equal(150 + ((length - 47520 + 319) / 320), fromMono.Frames);
        var decoded = await codec.DecodeAsync(fromMono, TestContext.Current.CancellationToken);
        Assert.Equal(47520 + ((fromMono.Frames - 150) * 320), decoded.FrameCount);

        await Assert.ThrowsAsync<ArgumentException>(() => codec.DecodeAsync(new CodecCodes(fromMono.Codebooks, fromMono.Frames, fromMono.Values, new float[] { 1f }), TestContext.Current.CancellationToken));
    }

    // Clips of 3 and 4 frames: one chunk whose frame-rate convolutions pad by 3 on each side, so at 3 frames the reflect padding first extends the
    // signal by zeros (transformers' _pad1d).
    [Theory]
    [InlineData(false, 3)]
    [InlineData(true, 3)]
    [InlineData(false, 4)]
    [InlineData(true, 4)]
    public async Task Short_clips_match_the_reference(bool gpu, int frames)
    {
        AudioModels.Require(AudioModels.Model(Model), AudioModels.Reference($"encodec48_short{frames}_codes.i32"));
        using var model = AudioModels.Load(AudioModels.Open(gpu), AudioModels.Model(Model));
        using var codec = AudioModels.Client<IAudioCodec>(model);
        var input = AudioModels.Floats("encodec48_in.f32").AsMemory(0, frames * 320 * 2);
        var codes = await codec.EncodeAsync(new AudioBuffer(input, 48000, 2), new AudioCodecOptions { Codebooks = 4 }, TestContext.Current.CancellationToken);
        var expected = AudioModels.Ints($"encodec48_short{frames}_codes.i32");
        var scales = AudioModels.Floats($"encodec48_short{frames}_scales.f32");
        Assert.Equal(frames, codes.Frames);
        Assert.Equal(expected, codes.Values.ToArray());
        Assert.Single(scales);
        Assert.True(Math.Abs(codes.Scales.Span[0] - scales[0]) <= 1e-5 * scales[0], $"scale: {codes.Scales.Span[0]} vs {scales[0]}");

        var reference = AudioModels.Floats($"encodec48_short{frames}_dec.f32");
        var decoded = await codec.DecodeAsync(new CodecCodes(4, frames, expected, scales), TestContext.Current.CancellationToken);
        Assert.Equal(reference.Length, decoded.Samples.Length);
        double error = AudioModels.RelativeRms(decoded.Samples.Span, reference);
        ParityReport.Write($"encodec 48 kHz {AudioModels.Provider(gpu)} {frames}-frame clip: decoded audio relative RMS {error:E2}");
        Assert.True(error < 1e-3, $"relative RMS {error}");
    }

    // Lengths around the chunk boundaries (stride 47520, chunks of 48000 samples = 150 frames): shorter than a frame, a chunk reaching just past a
    // stride (the next chunk would lie in its overlap), whole strides, strides + the overlap, and a short last chunk after whole ones.
    public static TheoryData<bool, int> RoundTripLengths()
    {
        var data = new TheoryData<bool, int>();
        foreach (bool gpu in new[] { false, true })
        {
            foreach (int length in new[] { 100, 47520, 47620, 48000, 48001, 49520, 95040, 95340, 95520, 95521 })
            {
                data.Add(gpu, length);
            }
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(RoundTripLengths))]
    public async Task Any_length_round_trips(bool gpu, int length)
    {
        AudioModels.Require(AudioModels.Model(Model), AudioModels.Reference("encodec48_in.f32"));
        using var model = AudioModels.Load(AudioModels.Open(gpu), AudioModels.Model(Model));
        using var codec = AudioModels.Client<IAudioCodec>(model);
        var input = new AudioBuffer(AudioModels.Floats("encodec48_in.f32").AsMemory(0, 2 * length), 48000, 2);
        var codes = await codec.EncodeAsync(input, cancellationToken: TestContext.Current.CancellationToken);

        // Chunks until one reaches the end: all whole but the last.
        int chunks = length <= 48000 ? 1 : 1 + ((length - 48000 + 47519) / 47520);
        int lastLength = length - ((chunks - 1) * 47520);
        Assert.Equal(chunks, codes.Scales.Length);
        Assert.Equal(((chunks - 1) * 150) + ((lastLength + 319) / 320), codes.Frames);

        var decoded = await codec.DecodeAsync(codes, TestContext.Current.CancellationToken);
        Assert.Equal(2, decoded.Channels);
        Assert.True(decoded.FrameCount >= length, $"{decoded.FrameCount} frames for {length} samples");
        Assert.All(decoded.Samples.ToArray(), v => Assert.True(float.IsFinite(v)));

        // The codec keeps the signal recognizable (6 kbps on speech: relative RMS well below 1).
        double error = AudioModels.RelativeRms(decoded.Samples.Span[..(2 * length)], input.Samples.Span);
        ParityReport.Write($"encodec 48 kHz {AudioModels.Provider(gpu)} round trip of {length} samples: {chunks} chunks, relative RMS {error:E2}");
        Assert.True(length < 320 || error < 0.8, $"relative RMS {error}");
    }
}
