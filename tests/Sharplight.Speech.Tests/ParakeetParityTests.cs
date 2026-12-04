using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// Parakeet (FastConformer) checkpoints of Hugging Face transformers against transformers itself (fixtures from
/// <c>tools/make_parakeet_fixtures.py</c>) on jfk.wav and a 29 s LibriSpeech recording, each one variable-length window: NeMo's log-mel
/// features, the encoder output, and token-exact greedy decoding (CTC for parakeet-ctc-0.6b, TDT for parakeet-tdt-0.6b-v3) through the
/// speech-recognition task client of the service container, on the CPU and on Vulkan. moondream/parakeet-ultra (a post-trained
/// parakeet-tdt-0.6b-v3 with a voice-activity head that is not imported) has no processor files; its fixtures come from transformers with
/// parakeet-tdt-0.6b-v3's processor and tokenizer configs next to the release's weights, and the import needs none of them.
/// </summary>
public sealed class ParakeetParityTests
{
    // Checkpoints whose encoder weights are f16 (moondream/parakeet-ultra: linears, convolutions and bias_u / bias_v; the rest f32).
    private static readonly string[] HalfWeightModels = ["parakeet-ultra"];

    /// <summary>The checkpoints, recordings and devices.</summary>
    public static TheoryData<string, string, string> Cases()
    {
        var cases = new TheoryData<string, string, string>();
        foreach (string model in new[] { "parakeet-ctc-0.6b", "parakeet-tdt-0.6b-v3", "parakeet-ultra" })
        {
            foreach (string clip in new[] { SpeechEnvironment.JfkName, SpeechEnvironment.LibriSpeechName })
            {
                cases.Add(model, clip, "cpu");
                cases.Add(model, clip, "vulkan");
            }
        }

        return cases;
    }

    /// <summary>The log-mel features match transformers' <c>ParakeetFeatureExtractor</c>.</summary>
    [Theory]
    [InlineData("parakeet-ctc-0.6b", SpeechEnvironment.JfkName)]
    [InlineData("parakeet-tdt-0.6b-v3", SpeechEnvironment.LibriSpeechName)]
    [InlineData("parakeet-ultra", SpeechEnvironment.JfkName)]
    public void FeaturesMatchTransformers(string name, string clip)
    {
        using var model = Load(name, clip, "cpu");
        using var fixture = SpeechEnvironment.Fixture($"{name}.json");
        var expected = fixture.RootElement.GetProperty(clip).GetProperty("features");
        var samples = WavFile.Read(SpeechEnvironment.Audio(clip)).ConvertTo(16000, 1).Samples.ToArray();
        var features = AudioFeatureExtractors.Create(model).Extract(samples);
        var timeMajor = TimeMajor(features, expected.GetProperty("rows").GetInt32());
        double error = SpeechEnvironment.MaxError(timeMajor, expected, out double scale);
        TestContext.Current.TestOutputHelper?.WriteLine($"{name} {clip}: log-mel max abs error {error:G3} (max abs {scale:G3})");
        Assert.True(error < 1e-3, $"log-mel max abs error {error:G3} (scale {scale:G3})");
    }

    /// <summary>The graph front end (<see cref="AudioFeatureExtraction.Graph"/>, #752) on the CPU and the GPU meets the same bound.</summary>
    [Theory]
    [InlineData("parakeet-ctc-0.6b", SpeechEnvironment.JfkName, "cpu")]
    [InlineData("parakeet-ctc-0.6b", SpeechEnvironment.JfkName, "vulkan")]
    [InlineData("parakeet-tdt-0.6b-v3", SpeechEnvironment.LibriSpeechName, "cpu")]
    [InlineData("parakeet-tdt-0.6b-v3", SpeechEnvironment.LibriSpeechName, "vulkan")]
    public void GraphFeaturesMatchTransformers(string name, string clip, string device)
    {
        using var model = Load(name, clip, device);
        using var fixture = SpeechEnvironment.Fixture($"{name}.json");
        var expected = fixture.RootElement.GetProperty(clip).GetProperty("features");
        var samples = WavFile.Read(SpeechEnvironment.Audio(clip)).ConvertTo(16000, 1).Samples.ToArray();
        var extractor = AudioFeatureExtractors.Create(model, ModelComponentRoles.FeatureExtractor, AudioFeatureExtraction.Graph);
        using var _ = extractor as IDisposable;
        Assert.IsType<GraphLogMelSpectrogram>(extractor);
        var timeMajor = TimeMajor(extractor.Extract(samples), expected.GetProperty("rows").GetInt32());
        double error = SpeechEnvironment.MaxError(timeMajor, expected, out double scale);
        TestContext.Current.TestOutputHelper?.WriteLine($"{name} {clip} {device}: graph log-mel max abs error {error:G3} (max abs {scale:G3})");
        Assert.True(error < 1e-3, $"graph log-mel max abs error {error:G3} (scale {scale:G3}) on {device}");
    }

    /// <summary>The checkpoints with f16 weights and their recordings, on the GPU.</summary>
    public static TheoryData<string, string> HalfWeightGpuCases()
    {
        var cases = new TheoryData<string, string>();
        foreach (string model in HalfWeightModels)
        {
            cases.Add(model, SpeechEnvironment.JfkName);
            cases.Add(model, SpeechEnvironment.LibriSpeechName);
        }

        return cases;
    }

    /// <summary>
    /// The encoder output matches transformers' encoder (relative to its largest value): 1e-3 on the CPU and for f32 checkpoints. On the GPU,
    /// matmuls on f16 weights read their activations rounded to f16 at the default <see cref="MatrixPrecision.Strict"/> (parakeet-ultra
    /// stores its encoder linears and convolutions in f16), which moves its encoder by up to 1.26e-3 relative on NVIDIA Vulkan (RTX PRO 6000;
    /// 3.3e-4 - 8.5e-4 on the RTX 4090, Vulkan and CUDA, #983), so their GPU bound is 5e-3 as GigaAM's;
    /// <see cref="GpuEncoderMatchesTransformersAtFullPrecision"/> checks the graph itself tightly.
    /// </summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void EncoderMatchesTransformers(string name, string clip, string device)
        => CheckEncoder(name, clip, device, device != "cpu" && HalfWeightModels.Contains(name) ? 5e-3 : 1e-3, MatrixPrecision.Strict);

    /// <summary>
    /// With f32-accurate activations for the f16 weights (<see cref="MatrixPrecision.Full"/>), the GPU encoder of an f16 checkpoint matches
    /// transformers as closely as the CPU's (3.6e-6 - 4.9e-6 relative on the RTX 4090, Vulkan and CUDA, #983).
    /// </summary>
    [Theory]
    [MemberData(nameof(HalfWeightGpuCases))]
    public void GpuEncoderMatchesTransformersAtFullPrecision(string name, string clip)
        => CheckEncoder(name, clip, "vulkan", 1e-4, MatrixPrecision.Full);

    private static void CheckEncoder(string name, string clip, string device, double tolerance, MatrixPrecision precision)
    {
        using var model = Load(name, clip, device, precision);
        using var fixture = SpeechEnvironment.Fixture($"{name}.json");
        var entry = fixture.RootElement.GetProperty(clip);
        var expected = entry.GetProperty("encoder");
        var samples = WavFile.Read(SpeechEnvironment.Audio(clip)).ConvertTo(16000, 1).Samples.ToArray();
        var features = AudioFeatureExtractors.Create(model).Extract(samples);
        int frames = entry.GetProperty("features").GetProperty("rows").GetInt32();
        int rows = expected.GetProperty("rows").GetInt32();
        using var encoder = model.CompileComponent(ModelComponentRoles.Encoder, symbolBounds: null, cancellationToken: TestContext.Current.CancellationToken);
        encoder.SetInput<float>(encoder.Graph.Input(InputRole.AudioFeatures), TimeMajor(features, frames));
        encoder.SetInput<int>(encoder.Graph.Input(InputRole.Positions), Enumerable.Range(0, (2 * rows) - 1).Select(i => rows - 1 - i).ToArray());
        var run = new RunParameters();
        run.Symbols[WellKnown.AudioFrameSymbol] = frames;
        encoder.Run(run);
        var output = new float[expected.GetProperty("count").GetInt32()];
        encoder.GetOutput<float>(WellKnown.HiddenOutput, output);
        double error = SpeechEnvironment.MaxError(output, expected, out double scale);
        TestContext.Current.TestOutputHelper?.WriteLine($"{name} {clip} {device} ({precision}): encoder max abs error {error:G3} of max abs {scale:G3}");
        Assert.True(error < tolerance * scale, $"encoder max abs error {error:G3} of max |value| {scale:G3} on {device} ({precision})");
    }

    /// <summary>Greedy decoding through the task client gives transformers' tokens and text.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public async Task GreedyTokensMatchTransformers(string name, string clip, string device)
    {
        string path = SpeechEnvironment.HuggingFace(name);
        Skip(path, clip, device);
        using var fixture = SpeechEnvironment.Fixture($"{name}.json");
        var expected = fixture.RootElement.GetProperty(clip);
        var services = new ServiceCollection().AddSharplight()
            .AddSpeechRecognizer(o =>
            {
                o.ModelPath = path;
                o.Devices = [new DeviceSlot { Device = SpeechEnvironment.Device(device)! }];
            });
        await using var provider = services.BuildServiceProvider();
        var recognizer = provider.GetRequiredService<ISpeechRecognizer>();
        var result = await recognizer.TranscribeAsync(WavFile.Read(SpeechEnvironment.Audio(clip)), new SpeechRecognitionOptions { Timestamps = TimestampGranularity.Word },
            TestContext.Current.CancellationToken);
        TestContext.Current.TestOutputHelper?.WriteLine($"{name} {clip} {device}: {result.Text}");
        Assert.Equal(ExpectedTokens(name, expected), result.Segments.SelectMany(s => s.Tokens).ToArray());
        Assert.Equal(expected.GetProperty("text").GetString()!.Trim(), result.Text);
        var segment = Assert.Single(result.Segments);
        Assert.NotEmpty(segment.Words);
        Assert.True(segment.Words.Zip(segment.Words.Skip(1)).All(p => p.First.Start <= p.Second.Start), "word times must not decrease");
    }

    // CTC: transformers' per-row argmax, repeats merged and blanks dropped; TDT: the generated ids without the start token and blanks.
    private static int[] ExpectedTokens(string name, System.Text.Json.JsonElement expected)
    {
        using var config = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(Path.Combine(SpeechEnvironment.HuggingFace(name), "config.json")));
        var root = config.RootElement;
        int[] ids = [.. expected.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32())];
        if (root.GetProperty("model_type").GetString() == "parakeet_ctc")
        {
            int blank = root.GetProperty("pad_token_id").GetInt32();
            return [.. ids.Where((id, i) => id != blank && (i == 0 || ids[i - 1] != id))];
        }

        int tdtBlank = root.GetProperty("blank_token_id").GetInt32();
        return [.. ids.Skip(1).Where(id => id != tdtBlank)];
    }

    private static float[] TimeMajor(AudioFeatures features, int frames)
    {
        var result = new float[frames * features.Channels];
        for (int c = 0; c < features.Channels; c++)
        {
            for (int t = 0; t < frames; t++)
            {
                result[(t * features.Channels) + c] = features.Values[(c * features.Frames) + t];
            }
        }

        return result;
    }

    private static TaskModel Load(string name, string clip, string device, MatrixPrecision precision = MatrixPrecision.Strict)
    {
        string path = SpeechEnvironment.HuggingFace(name);
        Skip(path, clip, device);
        return TaskModel.Load(TestHost.Loader, new TaskLoadOptions
        {
            ModelPath = path,
            Devices = [new DeviceSlot { Device = SpeechEnvironment.Device(device)! }],
            MatrixPrecision = precision,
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
