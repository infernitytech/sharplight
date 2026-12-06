using Sharplight.Audio;
using Sharplight.Tasks;

namespace Sharplight.AudioModels.Tests;

/// <summary>MusicGen small (and medium, large, the stereo models and melody, when present) against transformers' MusicgenForConditionalGeneration: greedy codes with guidance 3 token by token, the decoded audio, the streaming path.</summary>
public class MusicGenTests
{
    private const string Model = "musicgen-small";
    private const string Prompt = "80s pop track with bassy drums and synth";

    private static void RequireAll()
        => AudioModels.Require(AudioModels.Model(Model), AudioModels.Reference("musicgen_codes.i32"), AudioModels.Reference("musicgen_audio.f32"));

    /// <summary>The reference files of a model: <c>musicgen_*</c> for small, <c>&lt;model&gt;_*</c> for the others (tools/audio-reference/reference_musicgen.py).</summary>
    private static string ReferenceOf(string model, string file) => (model == Model ? "musicgen" : model) + "_" + file;

    [Theory]
    [InlineData(false, Model)]
    [InlineData(true, Model)]
    [InlineData(false, "musicgen-medium")]
    [InlineData(true, "musicgen-medium")]
    [InlineData(false, "musicgen-large")]
    [InlineData(true, "musicgen-large")]
    [InlineData(false, "musicgen-stereo-small")]
    [InlineData(true, "musicgen-stereo-small")]
    [InlineData(false, "musicgen-stereo-medium")]
    [InlineData(true, "musicgen-stereo-medium")]
    [InlineData(false, "musicgen-melody")]
    [InlineData(true, "musicgen-melody")]
    [InlineData(false, "musicgen-stereo-melody")]
    [InlineData(true, "musicgen-stereo-melody")]
    [InlineData(false, "musicgen-melody-large")]
    [InlineData(true, "musicgen-melody-large")]
    [InlineData(false, "musicgen-stereo-melody-large")]
    [InlineData(true, "musicgen-stereo-melody-large")]
    public async Task Greedy_codes_and_audio_match_the_reference(bool gpu, string name)
    {
        // Stereo models predict 8 codebooks (left and right alternating) and decode two channels, interleaved in the reference audio.
        int channels = name.Contains("stereo", StringComparison.Ordinal) ? 2 : 1;
        AudioModels.Require(AudioModels.Model(name), AudioModels.Reference(ReferenceOf(name, "codes.i32")), AudioModels.Reference(ReferenceOf(name, "audio.f32")));
        using var model = AudioModels.Load(AudioModels.Open(gpu), AudioModels.Model(name));
        using var generator = ClientOrSkip(model, name);
        Assert.Equal(32000, generator.SampleRate);
        var expected = AudioModels.Ints(ReferenceOf(name, "codes.i32"));
        int frames = expected.Length / (4 * channels);
        // A reference may use its own prompt (<model>_prompt.txt): greedy codes flip at near-ties of the guided logits, so each reference avoids one.
        string prompt = File.Exists(AudioModels.Reference(ReferenceOf(name, "prompt.txt"))) ? File.ReadAllText(AudioModels.Reference(ReferenceOf(name, "prompt.txt"))) : Prompt;
        var request = new MusicGenerationRequest { Prompt = prompt, Duration = TimeSpan.FromSeconds(frames / generator.FrameRate), Melody = MelodyOf(name) };
        Assert.Equal(request.Melody is not null, generator.Capabilities.SupportsMelody);
        var options = new MusicGenerationOptions { Greedy = true };

        var codes = await generator.GenerateCodesAsync(request, options, TestContext.Current.CancellationToken);
        Assert.Equal(frames, codes.Frames);
        Assert.Equal(4 * channels, codes.Codebooks);
        int wrong = expected.Where((v, i) => v != codes.Values.Span[i]).Count();
        int first = Enumerable.Range(0, expected.Length).Where(i => expected[i] != codes.Values.Span[i]).Select(i => i % frames).DefaultIfEmpty(-1).Min();
        ParityReport.Write($"{name} {AudioModels.Provider(gpu)}: {wrong} of {expected.Length} greedy codes differ" + (wrong > 0 ? $" (from frame {first})" : ""));
        Assert.True(wrong == 0, $"{wrong} of {expected.Length} codes differ");

        var audio = (await generator.GenerateAsync(request, options, TestContext.Current.CancellationToken)).Audio;
        var reference = AudioModels.Floats(ReferenceOf(name, "audio.f32"));
        Assert.Equal(channels, audio.Channels);
        Assert.Equal(reference.Length, audio.Samples.Length);
        double error = AudioModels.RelativeRms(audio.Samples.Span, reference);
        ParityReport.Write($"{name} {AudioModels.Provider(gpu)}: audio relative RMS {error:E2}");
        // The stereo checkpoints store f16 weights, which the GPUs multiply with f16 activations by default (MatrixPrecision.Full: 4e-6 on CUDA).
        double bound = gpu && channels == 2 ? 5e-3 : 2e-3;
        Assert.True(error < bound, $"relative RMS {error}");
    }

    [Theory]
    [InlineData(Model)]
    [InlineData("musicgen-stereo-small")]
    [InlineData("musicgen-melody")]
    public async Task Streaming_pieces_add_up_to_the_music(string name)
    {
        AudioModels.Require(AudioModels.Model(name), AudioModels.Reference(ReferenceOf(name, "codes.i32")), AudioModels.Reference(ReferenceOf(name, "audio.f32")));
        int channels = name.Contains("stereo", StringComparison.Ordinal) ? 2 : 1;
        using var model = AudioModels.Load(AudioModels.Open(gpu: false), AudioModels.Model(name));
        using var generator = AudioModels.Client<IMusicGenerator>(model);
        var expected = AudioModels.Ints(ReferenceOf(name, "codes.i32"));
        int frames = expected.Length / (4 * channels);
        string promptFile = AudioModels.Reference(ReferenceOf(name, "prompt.txt"));
        var request = new MusicGenerationRequest
        {
            Prompt = File.Exists(promptFile) ? File.ReadAllText(promptFile) : Prompt,
            Duration = TimeSpan.FromSeconds(frames / generator.FrameRate),
            Melody = MelodyOf(name),
        };
        var samples = new List<float>();
        int pieces = 0;
        AudioGenerationResult? result = null;
        await foreach (var update in generator.GenerateStreamingAsync(request, new MusicGenerationOptions { Greedy = true }, TestContext.Current.CancellationToken))
        {
            if (update.Preview is { } piece)
            {
                Assert.Equal(channels, piece.Channels);
                samples.AddRange(piece.Samples.Span);
                pieces++;
            }

            result = update.Result ?? result;
        }

        Assert.NotNull(result);
        Assert.Equal(samples.Count, result.Audio.Samples.Length);

        var reference = AudioModels.Floats(ReferenceOf(name, "audio.f32"));
        Assert.Equal(reference.Length, samples.Count);
        Assert.True(pieces >= 1);
        double error = AudioModels.RelativeRms(samples.ToArray(), reference);
        Assert.True(error < 0.2, $"relative RMS {error}");
    }

    /// <summary>
    /// The music generator of a model; skips the 3.3 B melody models where they do not fit: at the default MatrixPrecision.Strict a GPU holds
    /// ~20 GB for their decoder, more than a 24 GB GPU has next to the codec (#935; SHARPLIGHT_MATRIX_PRECISION=reduced takes ~15 GB).
    /// </summary>
    private static IMusicGenerator ClientOrSkip(TaskModel model, string name)
    {
        try
        {
            return AudioModels.Client<IMusicGenerator>(model);
        }
        catch (InsufficientMemoryException error) when (name.EndsWith("-melody-large", StringComparison.Ordinal))
        {
            Assert.Skip($"{name} does not fit the device at this precision (SHARPLIGHT_MATRIX_PRECISION=reduced fits 24 GB): {error.Message}");
            throw;
        }
    }

    /// <summary>The reference melody of a melody model (<c>&lt;model&gt;_melody.f32</c>, 32 kHz mono), or null for the other models.</summary>
    private static AudioBuffer? MelodyOf(string model)
    {
        return model.Contains("melody", StringComparison.Ordinal) ? new AudioBuffer(AudioModels.Floats(ReferenceOf(model, "melody.f32")), 32000) : null;
    }

    [Fact]
    public void Melody_chroma_matches_the_feature_extractor()
    {
        const string name = "musicgen-melody";
        AudioModels.Require(AudioModels.Reference(ReferenceOf(name, "melody.f32")), AudioModels.Reference(ReferenceOf(name, "chroma.f32")));
        var chroma = new MelodyChroma(new MelodyChromaSettings(32000, 16384, 4096, 12, 960000));
        var expected = AudioModels.Floats(ReferenceOf(name, "chroma.f32"));
        var actual = chroma.OneHot(AudioModels.Floats(ReferenceOf(name, "melody.f32")));
        Assert.Equal(expected, actual);

        // Shorter than one FFT: centered zero padding, then the frames of one FFT size; silence picks bin 0.
        var silence = chroma.OneHot(new float[1000]);
        Assert.Equal(5 * 12, silence.Length);
        Assert.All(Enumerable.Range(0, 5), f => Assert.Equal(1f, silence[f * 12]));
    }

    [Fact]
    public async Task Melody_is_rejected_by_models_without_melody_conditioning()
    {
        RequireAll();
        using var model = AudioModels.Load(AudioModels.Open(gpu: false), AudioModels.Model(Model));
        using var generator = AudioModels.Client<IMusicGenerator>(model);
        Assert.False(generator.Capabilities.SupportsMelody);
        var request = new MusicGenerationRequest { Prompt = Prompt, Duration = TimeSpan.FromSeconds(0.1), Melody = new AudioBuffer(new float[32000], 32000) };
        await Assert.ThrowsAsync<ArgumentException>(() => generator.GenerateCodesAsync(request, cancellationToken: TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task Sampling_is_reproducible_with_a_seed()
    {
        RequireAll();
        using var model = AudioModels.Load(AudioModels.Open(gpu: false), AudioModels.Model(Model));
        using var generator = AudioModels.Client<IMusicGenerator>(model);
        var request = new MusicGenerationRequest { Prompt = Prompt, Duration = TimeSpan.FromSeconds(0.5) };
        var options = new MusicGenerationOptions { Seed = 7 };
        var a = await generator.GenerateCodesAsync(request, options, TestContext.Current.CancellationToken);
        var b = await generator.GenerateCodesAsync(request, options, TestContext.Current.CancellationToken);
        Assert.Equal(a.Values, b.Values);
        var c = await generator.GenerateCodesAsync(request, options with { Seed = 8 }, TestContext.Current.CancellationToken);
        Assert.NotEqual(a.Values, c.Values);
    }
}
