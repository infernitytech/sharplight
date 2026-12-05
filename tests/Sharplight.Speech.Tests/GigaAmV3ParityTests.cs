using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Architectures;
using Sharplight.Models;
using Sharplight.Package;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// ai-sage/GigaAM-v3 (conformer encoder: strided 1-D convolution subsampling, rotary attention; one head per revision) against the release's own
/// remote code in float32 on the CPU (fixtures from <c>tools/make_gigaam_v3_fixtures.py</c>) on jfk.wav, the 29 s LibriSpeech recording and
/// GigaAM's Russian example (<c>gigaam-example-ru.wav</c>, 11 s, the remote code's <c>download_short_audio</c>), each one full-context window: the
/// log-mel features, the encoder output, and token-exact greedy decoding through the speech-recognition task client, on the CPU and on the GPU
/// under test. The checkpoints live in <c>~/models/hf/GigaAM-v3-{e2e-rnnt,e2e-ctc,rnnt,ctc}</c> (the branches <c>e2e_rnnt</c> (= main) 7655ad7,
/// <c>e2e_ctc</c> cec030b, <c>rnnt</c> c7f128b and <c>ctc</c> 15ef3b5). The models are Russian: their English transcripts are phonetic guesses
/// (the raw revisions write English in Cyrillic, and the raw RNN-T emits nothing for the LibriSpeech recording), still token-exact.
/// </summary>
public sealed class GigaAmV3ParityTests
{
    /// <summary>GigaAM's Russian example recording.</summary>
    private const string RussianName = "gigaam-example-ru";

    /// <summary>The checkpoints, recordings and devices.</summary>
    public static TheoryData<string, string, string> Cases()
    {
        var cases = new TheoryData<string, string, string>();
        foreach (string model in new[] { "GigaAM-v3-e2e-rnnt", "GigaAM-v3-e2e-ctc", "GigaAM-v3-rnnt", "GigaAM-v3-ctc" })
        {
            foreach (string clip in new[] { SpeechEnvironment.JfkName, SpeechEnvironment.LibriSpeechName, RussianName })
            {
                cases.Add(model, clip, "cpu");
                cases.Add(model, clip, "vulkan");
            }
        }

        return cases;
    }

    /// <summary>The log-mel features match torchaudio's (GigaAM's FeatureExtractor).</summary>
    [Theory]
    [InlineData("GigaAM-v3-e2e-rnnt", SpeechEnvironment.JfkName)]
    [InlineData("GigaAM-v3-e2e-rnnt", SpeechEnvironment.LibriSpeechName)]
    [InlineData("GigaAM-v3-e2e-rnnt", RussianName)]
    public void FeaturesMatchReference(string name, string clip)
    {
        using var model = Load(name, clip, "cpu");
        using var fixture = SpeechEnvironment.Fixture(name + ".json");
        var expected = fixture.RootElement.GetProperty(clip).GetProperty("features");
        float[] samples = WavFile.Read(SpeechEnvironment.Audio(clip)).ConvertTo(16000, 1).Samples.ToArray();
        var features = AudioFeatureExtractors.Create(model).Extract(samples);
        Assert.Equal(expected.GetProperty("rows").GetInt32(), features.Frames);
        double error = SpeechEnvironment.MaxError(TimeMajor(features, features.Frames), expected, out double scale);
        TestContext.Current.TestOutputHelper?.WriteLine($"{name} {clip}: log-mel max abs error {error:G3} (max abs {scale:G3})");
        Assert.True(error < 5e-3, $"log-mel max abs error {error:G3} (scale {scale:G3})");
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

    /// <summary>
    /// The encoder output matches the reference encoder (relative to its largest value) at the default precision. On GPUs with tensor cores
    /// the f16 GEMM activations move the CTC revisions by up to 2.0e-3 relative on CUDA (RTX PRO 4500, #278) and 3.8e-3 on
    /// Vulkan (RTX PRO 6000, #489; tokens and text exact), so the GPU bound is 5e-3. GigaAM-v3-ctc amplifies them at encoder rows 329-331 of the
    /// LibriSpeech recording: 8.3e-3 relative on CUDA (RTX 4090; above 5e-3 on the RTX PRO 6000 too; split-f16 flash attention) and 9.4e-3 on Vulkan with
    /// <c>SHARPLIGHT_ATTN_SPLIT_F16=0</c>, about 1.2e-3 with the other attention kernel on either (#1011).
    /// Its GPU bound is 2e-2, like GigaAM-v4-ctc's looser one; <see cref="GpuEncoderMatchesReferenceWithF32Products"/> checks the graph itself tightly.
    /// </summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void EncoderMatchesReference(string name, string clip, string device)
        => CheckEncoder(name, clip, device, device == "cpu" ? 1e-3 : name == "GigaAM-v3-ctc" ? 2e-2 : 5e-3);

    /// <summary>Without the f16 tensor-core GEMMs, the GPU encoder matches the reference as closely as the CPU's.</summary>
    [Theory]
    [MemberData(nameof(GpuCases))]
    public void GpuEncoderMatchesReferenceWithF32Products(string name, string clip)
        => CheckEncoder(name, clip, "vulkan", 1e-4, DeviceFeatures.MatrixF16);

    private static void CheckEncoder(string name, string clip, string device, double tolerance, params string[] disabledFeatures)
    {
        using var model = Load(name, clip, device, disabledFeatures);
        using var fixture = SpeechEnvironment.Fixture(name + ".json");
        var expected = fixture.RootElement.GetProperty(clip).GetProperty("encoder");
        float[] samples = WavFile.Read(SpeechEnvironment.Audio(clip)).ConvertTo(16000, 1).Samples.ToArray();
        var features = AudioFeatureExtractors.Create(model).Extract(samples);
        int frames = features.Frames;
        int rows = expected.GetProperty("rows").GetInt32();
        using var encoder = model.CompileComponent("encoder");
        encoder.SetInput(encoder.Graph.Input(InputRole.AudioFeatures), TimeMajor(features, frames));
        encoder.SetInput(encoder.Graph.Input(InputRole.Positions), Enumerable.Range(0, rows).ToArray());
        var parameters = new RunParameters();
        parameters.Symbols[WellKnown.AudioFrameSymbol] = frames;
        encoder.Run(parameters);
        float[] hidden = new float[expected.GetProperty("count").GetInt32()];
        encoder.GetOutput("hidden", hidden);
        double error = SpeechEnvironment.MaxError(hidden, expected, out double scale);
        TestContext.Current.TestOutputHelper?.WriteLine($"{name} {clip} {device}{(disabledFeatures.Length > 0 ? " without " + string.Join(", ", disabledFeatures) : "")}: encoder max abs error {error:G3} of max abs {scale:G3}");
        Assert.True(error < tolerance * scale, $"encoder max abs error {error:G3} of max |value| {scale:G3} on {device}");
    }

    /// <summary>Greedy RNN-T / CTC decoding through the task client gives the reference's e2e tokens and text, the first word at its first token's row.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public async Task GreedyTokensMatchReference(string name, string clip, string device)
    {
        string path = SpeechEnvironment.HuggingFace(name);
        Skip(path, clip, device);
        using var fixture = SpeechEnvironment.Fixture(name + ".json");
        var expected = fixture.RootElement.GetProperty(clip).GetProperty("e2e");
        var services = new ServiceCollection().AddSharplight().AddSpeechRecognizer(o =>
        {
            o.ModelPath = path;
            o.Devices = [new DeviceSlot { Device = SpeechEnvironment.Device(device)! }];
        });
        await using var provider = services.BuildServiceProvider();
        var result = await provider.GetRequiredService<ISpeechRecognizer>().TranscribeAsync(
            WavFile.Read(SpeechEnvironment.Audio(clip)), new SpeechRecognitionOptions { Timestamps = TimestampGranularity.Word },
            TestContext.Current.CancellationToken);
        TestContext.Current.TestOutputHelper?.WriteLine($"{name} {clip} {device}: {result.Text}");
        Assert.Equal(expected.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray(), result.Segments.SelectMany(s => s.Tokens).ToArray());
        Assert.Equal(SingleSpaced(expected.GetProperty("text").GetString()!), result.Text);
        if (expected.GetProperty("ids").GetArrayLength() == 0)
        {
            return;
        }

        var segment = Assert.Single(result.Segments);
        Assert.NotEmpty(segment.Words);
        Assert.True(segment.Words.Zip(segment.Words.Skip(1)).All(p => p.First.Start <= p.Second.Start), "word times must not decrease");
        // 40 ms per encoder row (hop 10 ms, subsampling 4).
        Assert.Equal(expected.GetProperty("rows")[0].GetInt32() * 0.04, segment.Words[0].Start.TotalSeconds, 3);
    }

    /// <summary>
    /// A converted <c>.slm</c> package keeps the stored (bf16-rounded) window and filter bank and transcribes the Russian example with the
    /// reference's tokens.
    /// </summary>
    [Theory]
    [InlineData("GigaAM-v3-e2e-rnnt")]
    [InlineData("GigaAM-v3-ctc")]
    public async Task PackageTranscribesLikeTheReference(string name)
    {
        string source = SpeechEnvironment.HuggingFace(name);
        Skip(source, RussianName, "cpu");
        string directory = Path.Combine(Path.GetTempPath(), "sharplight-gigaam-v3-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string package = Path.Combine(directory, name + ".slm");
            TestHost.Packages.Convert(source, package, cancellationToken: TestContext.Current.CancellationToken);
            var info = ModelPackage.Inspect(package);
            Assert.Contains(info.Attachments, a => a.Name == SpeechRecognitionDescription.WindowAttachment);
            Assert.Contains(info.Attachments, a => a.Name == SpeechRecognitionDescription.MelFiltersAttachment);
            using var fixture = SpeechEnvironment.Fixture(name + ".json");
            var expected = fixture.RootElement.GetProperty(RussianName).GetProperty("e2e");
            var services = new ServiceCollection().AddSharplight().AddSpeechRecognizer(o =>
            {
                o.ModelPath = package;
                o.Devices = [new DeviceSlot { Device = SpeechEnvironment.Device("cpu")! }];
            });
            await using var provider = services.BuildServiceProvider();
            var result = await provider.GetRequiredService<ISpeechRecognizer>().TranscribeAsync(
                WavFile.Read(SpeechEnvironment.Audio(RussianName)), new SpeechRecognitionOptions(), TestContext.Current.CancellationToken);
            Assert.Equal(expected.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray(), result.Segments.SelectMany(s => s.Tokens).ToArray());
            Assert.Equal(SingleSpaced(expected.GetProperty("text").GetString()!), result.Text);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>
    /// The reference text as the recognizer writes it: trimmed (the raw CTC revision starts the LibriSpeech transcript with a space token) and
    /// runs of spaces as one. GigaAM's CTC decode joins every emitted character, so the raw CTC revision's runs of space tokens (LibriSpeech:
    /// "е  о  н д") stay doubled there, while frame recognizers collapse them (#1464); the token ids are still compared exactly (#1565).
    /// </summary>
    private static string SingleSpaced(string text) => string.Join(' ', text.Split(' ', StringSplitOptions.RemoveEmptyEntries));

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

    private static TaskModel Load(string name, string clip, string device, params string[] disabledFeatures)
    {
        string path = SpeechEnvironment.HuggingFace(name);
        Skip(path, clip, device);
        return TaskModel.Load(TestHost.Loader, new TaskLoadOptions
        {
            ModelPath = path,
            Devices = [new DeviceSlot { Device = SpeechEnvironment.Device(device)! }],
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
