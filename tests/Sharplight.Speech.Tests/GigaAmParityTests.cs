using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// ai-sage/GigaAM-v4 (Zapformer encoder; the e2e RNN-T head of the main <c>rnnt</c> revision and the e2e character CTC head of the <c>ctc</c>
/// revision) against the release's own remote code in float32 on the CPU (fixtures from <c>tools/make_gigaam_fixtures.py</c>) on jfk.wav, the
/// 29 s LibriSpeech recording and GigaAM's Russian example (<c>gigaam-example-ru.wav</c>, 11 s, from the GigaAM repository's test download),
/// each one full-context window: the log-mel features, the encoder output, and token-exact greedy decoding with the e2e head's text through
/// the speech-recognition task client of the service container, on the CPU and on the GPU under test. The checkpoints live in
/// <c>~/models/hf/GigaAM-v4</c> (revision 180301a, the <c>rnnt</c> main branch) and <c>~/models/hf/GigaAM-v4-ctc</c> (revision 5b81216, the
/// <c>ctc</c> branch). ai-sage/GigaAM-Multilingual-v2 (revision c9d7aee, language-conditioned: FiLM, late fusion) in
/// <c>~/models/hf/GigaAM-Multilingual-v2</c> runs with the language of each case (<c>clip@language</c>: jfk in English, the Russian example in
/// Russian, a LibriVox recording of Grimm's Rotkäppchen (public domain, 12 s from 0:25, <c>librivox-rotkaeppchen-de.wav</c>) in German and
/// in automatic mode — which gives other text — and jfk with the mixed tag "ru-en").
/// </summary>
public sealed class GigaAmParityTests
{
    /// <summary>GigaAM's Russian example recording.</summary>
    private const string RussianName = "gigaam-example-ru";

    /// <summary>The language-conditioned checkpoint.</summary>
    private const string Multilingual = "GigaAM-Multilingual-v2";

    /// <summary>The German recording of the multilingual cases.</summary>
    private const string GermanName = "librivox-rotkaeppchen-de";

    /// <summary>The checkpoints, recordings (fixture keys: <c>clip</c> or <c>clip@language</c>) and devices.</summary>
    public static TheoryData<string, string, string> Cases()
    {
        var cases = new TheoryData<string, string, string>();
        foreach (string model in new[] { "GigaAM-v4", "GigaAM-v4-ctc" })
        {
            foreach (string clip in new[] { SpeechEnvironment.JfkName, SpeechEnvironment.LibriSpeechName, RussianName })
            {
                cases.Add(model, clip, "cpu");
                cases.Add(model, clip, "vulkan");
            }
        }

        foreach (string clip in new[] { SpeechEnvironment.JfkName + "@en", RussianName + "@ru", GermanName + "@de", GermanName + "@auto", SpeechEnvironment.JfkName + "@ru-en" })
        {
            cases.Add(Multilingual, clip, "cpu");
            cases.Add(Multilingual, clip, "vulkan");
        }

        return cases;
    }

    /// <summary>The GPU cases of <see cref="Cases"/>.</summary>
    public static TheoryData<string, string> GpuCases()
    {
        var cases = new TheoryData<string, string>();
        foreach (var (name, clip, device) in Cases().Select(row => row.Data))
        {
            if (device == "vulkan")
            {
                cases.Add(name, clip);
            }
        }

        return cases;
    }

    /// <summary>The log-mel features match torchaudio's (GigaAM's FeatureExtractor).</summary>
    [Theory]
    [InlineData("GigaAM-v4", SpeechEnvironment.JfkName)]
    [InlineData("GigaAM-v4", SpeechEnvironment.LibriSpeechName)]
    [InlineData("GigaAM-v4", RussianName)]
    [InlineData(Multilingual, GermanName + "@de")]
    public void FeaturesMatchReference(string name, string clip)
    {
        using var model = Load(name, clip, "cpu");
        using var fixture = SpeechEnvironment.Fixture(name + ".json");
        var expected = fixture.RootElement.GetProperty(clip).GetProperty("features");
        float[] samples = WavFile.Read(SpeechEnvironment.Audio(Recording(clip))).ConvertTo(16000, 1).Samples.ToArray();
        var features = AudioFeatureExtractors.Create(model).Extract(samples);
        Assert.Equal(expected.GetProperty("rows").GetInt32(), features.Frames);
        double error = SpeechEnvironment.MaxError(TimeMajor(features, features.Frames), expected, out double scale);
        TestContext.Current.TestOutputHelper?.WriteLine($"{name} {clip}: log-mel max abs error {error:G3} (max abs {scale:G3})");
        Assert.True(error < 5e-3, $"log-mel max abs error {error:G3} (scale {scale:G3})");
    }

    /// <summary>The graph front end (<see cref="AudioFeatureExtraction.Graph"/>, #752) on the CPU and the GPU meets the same bound.</summary>
    [Theory]
    [InlineData("GigaAM-v4", SpeechEnvironment.JfkName, "cpu")]
    [InlineData("GigaAM-v4", SpeechEnvironment.JfkName, "vulkan")]
    [InlineData("GigaAM-v4", RussianName, "cpu")]
    [InlineData("GigaAM-v4", RussianName, "vulkan")]
    public void GraphFeaturesMatchReference(string name, string clip, string device)
    {
        using var model = Load(name, clip, device);
        using var fixture = SpeechEnvironment.Fixture(name + ".json");
        var expected = fixture.RootElement.GetProperty(clip).GetProperty("features");
        float[] samples = WavFile.Read(SpeechEnvironment.Audio(Recording(clip))).ConvertTo(16000, 1).Samples.ToArray();
        var extractor = AudioFeatureExtractors.Create(model, ModelComponentRoles.FeatureExtractor, AudioFeatureExtraction.Graph);
        using var _ = extractor as IDisposable;
        Assert.IsType<GraphLogMelSpectrogram>(extractor);
        var features = extractor.Extract(samples);
        Assert.Equal(expected.GetProperty("rows").GetInt32(), features.Frames);
        double error = SpeechEnvironment.MaxError(TimeMajor(features, features.Frames), expected, out double scale);
        TestContext.Current.TestOutputHelper?.WriteLine($"{name} {clip} {device}: graph log-mel max abs error {error:G3} (max abs {scale:G3})");
        Assert.True(error < 5e-3, $"graph log-mel max abs error {error:G3} (scale {scale:G3}) on {device}");
    }

    /// <summary>
    /// The encoder output matches the reference encoder (relative to its largest value) at the default precision. On GPUs with tensor cores
    /// the f16 weights take GEMMs with f16 activations, which the CTC revision amplifies (up to 3.1 % of the largest value on an RTX PRO 6000,
    /// #271) and which move Multilingual-v2 by up to 2.1e-3 relative (RTX 4090 Vulkan; 1.2e-3 on CUDA, #278); tokens and text stay exact.
    /// The GPU bound is 5e-2 for the CTC revision and 5e-3 otherwise (kept by #455: the character error rate does not depend on it);
    /// <see cref="GpuEncoderMatchesReferenceAtFullPrecision"/> and <see cref="GpuEncoderMatchesReferenceWithF32Products"/> check the graph itself tightly.
    /// </summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void EncoderMatchesReference(string name, string clip, string device)
        => CheckEncoder(name, clip, device, device == "cpu" ? 1e-3 : name == "GigaAM-v4-ctc" ? 5e-2 : 5e-3);

    /// <summary>Without the f16 tensor-core GEMMs, the GPU encoder matches the reference as closely as the CPU's.</summary>
    [Theory]
    [MemberData(nameof(GpuCases))]
    public void GpuEncoderMatchesReferenceWithF32Products(string name, string clip)
        => CheckEncoder(name, clip, "vulkan", 1e-4, DeviceFeatures.MatrixF16);

    /// <summary>
    /// With <see cref="MatrixPrecision.Full"/> the tensor-core GEMMs keep f32-accurate activations (split f16; CUDA's native f16 GEMM stands
    /// back), so the GPU encoder matches the reference as closely as the CPU's (#455).
    /// </summary>
    [Theory]
    [MemberData(nameof(GpuCases))]
    public void GpuEncoderMatchesReferenceAtFullPrecision(string name, string clip)
        => CheckEncoder(name, clip, "vulkan", 1e-4, MatrixPrecision.Full);

    private static void CheckEncoder(string name, string clip, string device, double tolerance, params string[] disabledFeatures)
        => CheckEncoder(name, clip, device, tolerance, MatrixPrecision.Strict, disabledFeatures);

    private static void CheckEncoder(string name, string clip, string device, double tolerance, MatrixPrecision precision, params string[] disabledFeatures)
    {
        using var model = Load(name, clip, device, precision, disabledFeatures);
        using var fixture = SpeechEnvironment.Fixture(name + ".json");
        var expected = fixture.RootElement.GetProperty(clip).GetProperty("encoder");
        float[] samples = WavFile.Read(SpeechEnvironment.Audio(Recording(clip))).ConvertTo(16000, 1).Samples.ToArray();
        var features = AudioFeatureExtractors.Create(model).Extract(samples);
        int frames = features.Frames;
        int rows = expected.GetProperty("rows").GetInt32();
        using var encoder = model.CompileComponent("encoder");
        encoder.SetInput(encoder.Graph.Input(InputRole.AudioFeatures), TimeMajor(features, frames));
        encoder.SetInput(encoder.Graph.Input(InputRole.Positions), Enumerable.Range(0, rows).ToArray());
        if (encoder.Graph.Inputs.FirstOrDefault(v => v.Input!.Name == "prompt") is { } prompt)
        {
            encoder.SetInput(prompt, LanguageVector(Language(clip), (int)prompt.Shape[1].Fixed));
        }
        var parameters = new RunParameters();
        parameters.Symbols[WellKnown.AudioFrameSymbol] = frames;
        encoder.Run(parameters);
        float[] hidden = new float[expected.GetProperty("count").GetInt32()];
        encoder.GetOutput("hidden", hidden);
        double error = SpeechEnvironment.MaxError(hidden, expected, out double scale);
        TestContext.Current.TestOutputHelper?.WriteLine($"{name} {clip} {device}{(disabledFeatures.Length > 0 ? " without " + string.Join(", ", disabledFeatures) : "")} {precision}: encoder max abs error {error:G3} of max abs {scale:G3}");
        Assert.True(error < tolerance * scale, $"encoder max abs error {error:G3} of max |value| {scale:G3} on {device}");
    }

    /// <summary>Greedy RNN-T / CTC decoding through the task client gives the reference's e2e tokens and text, the first word at its first token's row.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public async Task GreedyTokensMatchReference(string name, string clip, string device)
    {
        string path = SpeechEnvironment.HuggingFace(name);
        Skip(path, Recording(clip), device);
        using var fixture = SpeechEnvironment.Fixture(name + ".json");
        var expected = fixture.RootElement.GetProperty(clip).GetProperty("e2e");
        var services = new ServiceCollection().AddSharplight().AddSpeechRecognizer(o =>
        {
            o.ModelPath = path;
            o.Devices = [new DeviceSlot { Device = SpeechEnvironment.Device(device)! }];
        });
        await using var provider = services.BuildServiceProvider();
        var result = await provider.GetRequiredService<ISpeechRecognizer>().TranscribeAsync(
            WavFile.Read(SpeechEnvironment.Audio(Recording(clip))),
            new SpeechRecognitionOptions { Timestamps = TimestampGranularity.Word, Language = Language(clip) },
            TestContext.Current.CancellationToken);
        TestContext.Current.TestOutputHelper?.WriteLine($"{name} {clip} {device}: {result.Text}");
        Assert.Equal(expected.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray(), result.Segments.SelectMany(s => s.Tokens).ToArray());
        Assert.Equal(expected.GetProperty("text").GetString(), result.Text);
        var segment = Assert.Single(result.Segments);
        Assert.NotEmpty(segment.Words);
        Assert.True(segment.Words.Zip(segment.Words.Skip(1)).All(p => p.First.Start <= p.Second.Start), "word times must not decrease");
        // 40 ms per encoder row (hop 10 ms, subsampling 4).
        Assert.Equal(expected.GetProperty("rows")[0].GetInt32() * 0.04, segment.Words[0].Start.TotalSeconds, 3);
    }

    /// <summary>Unknown languages fail like the release's (<c>unknown_policy</c> "raise"); "kz" is the release's alias of "kk".</summary>
    [Fact]
    public async Task UnknownLanguageIsRejected()
    {
        string path = SpeechEnvironment.HuggingFace(Multilingual);
        Skip(path, SpeechEnvironment.JfkName, "cpu");
        var services = new ServiceCollection().AddSharplight().AddSpeechRecognizer(o =>
        {
            o.ModelPath = path;
            o.Devices = [new DeviceSlot { Device = SpeechEnvironment.Device("cpu")! }];
        });
        await using var provider = services.BuildServiceProvider();
        var recognizer = provider.GetRequiredService<ISpeechRecognizer>();
        var audio = WavFile.Read(SpeechEnvironment.Jfk);
        await Assert.ThrowsAsync<NotSupportedException>(() => recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { Language = "ja" },
            TestContext.Current.CancellationToken));
        var russian = WavFile.Read(SpeechEnvironment.Audio(RussianName));
        var kk = await recognizer.TranscribeAsync(russian, new SpeechRecognitionOptions { Language = "kk" }, TestContext.Current.CancellationToken);
        var kz = await recognizer.TranscribeAsync(russian, new SpeechRecognitionOptions { Language = "kz" }, TestContext.Current.CancellationToken);
        Assert.NotEmpty(kk.Text);
        Assert.Equal(kk.Segments.SelectMany(seg => seg.Tokens), kz.Segments.SelectMany(seg => seg.Tokens));
    }

    /// <summary>The recording of a fixture key (<c>clip</c> or <c>clip@language</c>).</summary>
    private static string Recording(string clip) => clip.Split('@')[0];

    /// <summary>The language of a fixture key, or <see langword="null"/>.</summary>
    private static string? Language(string clip) => clip.Contains('@', StringComparison.Ordinal) ? clip[(clip.IndexOf('@', StringComparison.Ordinal) + 1)..] : null;

    /// <summary>The release's slot vector of a language tag ("auto" = 0, the configured languages from 1, a mix "a-b" averaged).</summary>
    private static float[] LanguageVector(string? language, int slots)
    {
        string[] languages = ["ru", "en", "kk", "ky", "uz", "be", "fr", "es", "ba", "ka", "hy", "ro", "tk", "az", "tg", "de", "it", "nl", "pl", "pt", "tt"];
        string[] parts = (language ?? "auto").Split('-');
        float[] vector = new float[slots];
        foreach (string part in parts.Distinct())
        {
            vector[part == "auto" ? 0 : Array.IndexOf(languages, part) + 1] += 1f / parts.Distinct().Count();
        }

        return vector;
    }

    private static float[] TimeMajor(AudioFeatures features, int frames)
    {
        float[] values = new float[frames * features.Channels];
        for (int c = 0; c < features.Channels; c++)
        {
            for (int t = 0; t < frames; t++)
            {
                values[t * features.Channels + c] = features.Values[c * features.Frames + t];
            }
        }

        return values;
    }

    private static TaskModel Load(string name, string clip, string device, MatrixPrecision precision = MatrixPrecision.Strict, params string[] disabledFeatures)
    {
        string path = SpeechEnvironment.HuggingFace(name);
        Skip(path, Recording(clip), device);
        return TaskModel.Load(TestHost.Loader, new TaskLoadOptions
        {
            ModelPath = path,
            Devices = [new DeviceSlot { Device = SpeechEnvironment.Device(device)! }],
            MatrixPrecision = precision,
            DisabledFeatures = disabledFeatures.ToHashSet(StringComparer.Ordinal),
        });
    }

    private static void Skip(string path, string clip, string device)
    {
        if (!SpeechEnvironment.Available(path, device) || !File.Exists(SpeechEnvironment.Audio(clip)))
        {
            Assert.Skip($"{path}, {clip}.wav or the {device} device is missing.");
        }
    }
}
