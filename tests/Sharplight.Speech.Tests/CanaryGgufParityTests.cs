using System.Globalization;
using System.Runtime.InteropServices;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Import.Gguf;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// The transcribe.cpp Canary GGUFs (handy-computer/canary-1b-v2-gguf F16 and Q8_0, canary-1b-flash-gguf and canary-180m-flash-gguf Q8_0) against the
/// transformers fixture of the Hugging Face checkpoint (<c>canary-1b-v2.json</c>, see <see cref="CanaryParityTests"/>) on jfk.wav and a
/// 29 s LibriSpeech recording: the F16 file's encoder output and token-exact greedy decoding; the Q8_0 files' text (the flash models: aggregate tokenizers, 180m-flash with an encoder projection) against
/// transcribe.cpp's own (CPU) transcript of the same file.
/// </summary>
public sealed class CanaryGgufParityTests
{
    private const string F16 = "canary-1b-v2-F16.gguf";
    private const string Fixture = "canary-1b-v2.json";

    /// <summary>The recordings and devices.</summary>
    public static TheoryData<string, string> Cases()
    {
        var cases = new TheoryData<string, string>();
        foreach (string clip in new[] { SpeechEnvironment.JfkName, SpeechEnvironment.LibriSpeechName })
        {
            cases.Add(clip, "cpu");
            cases.Add(clip, "vulkan");
        }

        return cases;
    }

    /// <summary>
    /// The files and recordings against transcribe.cpp 0.5.2's (af4ea6d4) CPU transcripts (<c>transcribe-cli --backend cpu -l en</c>)
    /// </summary>
    public static TheoryData<string, string, string> QuantizedCases() => new()
    {
        { "canary-1b-v2-Q8_0.gguf", SpeechEnvironment.JfkName, "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country." },
        { "canary-1b-flash-Q8_0.gguf", SpeechEnvironment.JfkName, "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country." },
        {
            "canary-1b-flash-Q8_0.gguf", SpeechEnvironment.LibriSpeechName,
            "Linnell's pictures are a sort of Up Guards and Adam paintings, and Mason's exquisite idylls are as national as a Jingo poem. mister Birkitt Foster's landscapes smile at one much in the same way that mister Carker used to flash his teeth, and mister John Collier gives his sitter a cheerful slap on the back, before he says, like a shampooer in a Turkish bath, Next man"
        },
        { "canary-180m-flash-Q8_0.gguf", SpeechEnvironment.JfkName, "And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country." },
        {
            "canary-1b-v2-Q8_0.gguf", SpeechEnvironment.LibriSpeechName,
            "Linnell's pictures are a sort of upguards and Adam paintings, and Mason's exquisite idols are as national as a Jingo poem. Mr Birkitt Foster's landscapes smile at one much in the same way that Mr Carker used to flash his teeth, and Mr John Collier gives his sitter a cheerful slap on the back before he says, like a shampooer in a Turkish bath, Next man"
        },
        {
            "canary-180m-flash-Q8_0.gguf", SpeechEnvironment.LibriSpeechName,
            "Linnell's pictures are a sort of Upgard's and Adam paintings, and Mason's exquisite idylls are as national as a jingo poem. mister Burkitt Foster's landscapes smile at one much in the same way that mister Carker used to flash his teeth, and mister John Collier gives his sitter a cheerful slap on the back, before he says, like a shampoo in a Turkish bath, Next man"
        },
    };

    /// <summary>The F16 file's encoder output matches transformers' encoder (relative to its largest value; f16 weights).</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void EncoderMatchesTransformers(string clip, string device)
    {
        string path = SpeechEnvironment.SpeechGguf(F16);
        Skip(path, clip, device);
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = SpeechEnvironment.Device(device)! }] });
        using var fixture = SpeechEnvironment.Fixture(Fixture);
        var expected = fixture.RootElement.GetProperty(clip).GetProperty("encoder");
        var samples = WavFile.Read(SpeechEnvironment.Audio(clip)).ConvertTo(16000, 1).Samples.ToArray();
        var features = AudioFeatureExtractors.Create(model).Extract(samples);
        using var encoder = new SpeechEncoder(model, WellKnown.EncoderOutput);
        var window = new float[features.Channels * features.Frames];
        features.CopyWindow(0, features.Frames, window);
        encoder.Encode(window, features.Frames);
        Assert.Equal(expected.GetProperty("rows").GetInt32(), encoder.Rows);
        double error = SpeechEnvironment.MaxError(encoder.Output.ToArray(), expected, out double scale);
        TestContext.Current.TestOutputHelper?.WriteLine($"{clip} {device}: encoder max abs error {error:G3} of max abs {scale:G3}");
        Assert.True(error < 2e-2 * scale, $"encoder max abs error {error:G3} of max |value| {scale:G3} on {device}");
    }

    /// <summary>Greedy decoding of the F16 file through the task client gives transformers' tokens and text.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public async Task GreedyTokensMatchTransformers(string clip, string device)
    {
        string path = SpeechEnvironment.SpeechGguf(F16);
        Skip(path, clip, device);
        using var fixture = SpeechEnvironment.Fixture(Fixture);
        var expected = fixture.RootElement.GetProperty(clip);
        var result = await Transcribe(path, clip, device);
        int prompt = expected.GetProperty("prompt").GetArrayLength();
        int[] ids = [.. expected.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).Skip(prompt)];
        int end = ids.Length > 0 && ids[^1] == 3 ? ids.Length - 1 : ids.Length;
        Assert.Equal(ids[..end], result.Segments.SelectMany(s => s.Tokens).ToArray());
        Assert.Equal(expected.GetProperty("text").GetString()!.Trim(), result.Text);
    }

    /// <summary>The quantized files and the small model with an encoder projection give transcribe.cpp's text.</summary>
    [Theory]
    [MemberData(nameof(QuantizedCases))]
    public async Task QuantizedFilesMatchTranscribeCpp(string file, string clip, string text)
    {
        string path = SpeechEnvironment.SpeechGguf(file);
        Skip(path, clip, "cpu");
        var result = await Transcribe(path, clip, "cpu");
        Assert.Equal(text, result.Text);
    }

    /// <summary>The prompt, languages and stop token come from the file's special-token ids, as the Hugging Face import writes them.</summary>
    [Fact]
    public void SpeechMetadataMatchesTheHuggingFaceImport()
    {
        string path = SpeechEnvironment.SpeechGguf(F16);
        if (!File.Exists(path))
        {
            Assert.Skip($"{path} is missing.");
        }

        using var fixture = SpeechEnvironment.Fixture(Fixture);
        int[] prompt = [.. fixture.RootElement.GetProperty(SpeechEnvironment.JfkName).GetProperty("prompt").EnumerateArray().Select(e => e.GetInt32())];
        var source = GgufImporter.Open(path);
        try
        {
            var metadata = source.Metadata;
            int[] template = (int[])metadata[SpeechKeys.PromptTemplateIds];
            var languages = (string[])metadata[SpeechKeys.Languages];
            var languageIds = (int[])metadata[SpeechKeys.LanguageIds];
            int english = languageIds[Array.IndexOf(languages, "en")];
            Assert.Equal(prompt, template.Select(id => id is -1 or -2 ? english : id).ToArray());
            Assert.Equal(3, Convert.ToInt32(metadata[SpeechKeys.EndId], CultureInfo.InvariantCulture));
            Assert.Equal(25, languages.Length);

            // The stored decoder positions are NeMo's FixedPositionalEncoding buffer: sin and cos interleaved (even / odd channels), scaled by
            // 1 / √hidden. transformers' Canary (and so the Hugging Face import) concatenates [sin | cos] with the same frequencies instead; the
            // greedy tokens agree either way on both clips (GreedyTokensMatchTransformers).
            var positions = source.Weights["decoder.position_embedding.weight"];
            int channels = (int)positions.Shape[1].Fixed;
            var bytes = new byte[positions.Source!.ByteLength];
            positions.Source.Read(0, bytes);
            var table = MemoryMarshal.Cast<byte, float>(bytes);
            double increment = Math.Log(Math.Pow(10000, (channels - 2.0) / channels)) / ((channels / 2) - 1);
            double error = 0;
            foreach (int position in (int[])[0, 1, 7, 100, 511])
            {
                for (int i = 0; i < channels / 2; i++)
                {
                    float angle = position * (float)Math.Exp(-increment * (float)i);
                    error = Math.Max(error, Math.Abs(table[(position * channels) + (2 * i)] - (Math.Sin(angle) / Math.Sqrt(channels))));
                    error = Math.Max(error, Math.Abs(table[(position * channels) + (2 * i) + 1] - (Math.Cos(angle) / Math.Sqrt(channels))));
                }
            }

            Assert.True(error < 1e-5, $"position table differs by {error:G3}");
        }
        finally
        {
            foreach (var resource in source.OwnedResources)
            {
                resource.Dispose();
            }
        }
    }

    private static async Task<SpeechRecognitionResult> Transcribe(string path, string clip, string device)
    {
        var services = new ServiceCollection().AddSharplight()
            .AddSpeechRecognizer(o =>
            {
                o.ModelPath = path;
                o.Devices = [new DeviceSlot { Device = SpeechEnvironment.Device(device)! }];
            });
        await using var provider = services.BuildServiceProvider();
        var recognizer = provider.GetRequiredService<ISpeechRecognizer>();
        var result = await recognizer.TranscribeAsync(WavFile.Read(SpeechEnvironment.Audio(clip)), new SpeechRecognitionOptions { Language = "en" },
            TestContext.Current.CancellationToken);
        TestContext.Current.TestOutputHelper?.WriteLine($"{Path.GetFileName(path)} {clip} {device}: {result.Text}");
        return result;
    }

    private static void Skip(string path, string clip, string device)
    {
        if (!SpeechEnvironment.Available(path, device) || !File.Exists(SpeechEnvironment.Audio(clip)))
        {
            Assert.Skip($"{path}, {clip}.wav or the {device} device is missing.");
        }
    }
}
