using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// The Q8_0 GGUFs of Nemotron 3.5 ASR streaming (#1464) against NVIDIA's F32 safetensors release (<c>~/models/hf/nemotron-3.5-asr-streaming-0.6b</c>) on the
/// CPU: transcribe.cpp's <c>parakeet</c> file (<c>handy-computer/nemotron-3.5-asr-streaming-0.6b-gguf</c>, <see cref="Sharplight.Import.Gguf"/>'s
/// <c>ParakeetGgufMapping</c>) and NVIDIA's own <c>asr</c> file (<c>nemotron-3.5-asr-streaming-0.6b.q8_0.gguf</c>, <c>NemoAsrGgufMapping</c>), both in
/// <c>~/models/speech-gguf</c>. The encoder rows stay within a small relative RMS of the F32 rows, and offline and live transcription
/// (<see cref="ISpeechRecognizer.TranscribeLiveAsync"/>, natively streamed) give the F32 model's text.
/// </summary>
public sealed class NemotronAsrGgufParityTests
{
    private const string Reference = "nemotron-3.5-asr-streaming-0.6b";

    // Chunk rows of the release's streaming lookahead (3).
    private const int StreamingChunkRows = 4;

    /// <summary>The GGUF files and recordings.</summary>
    public static TheoryData<string, string> Cases()
    {
        var cases = new TheoryData<string, string>();
        foreach (string file in new[] { "nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf", "nemotron-3.5-asr-streaming-0.6b.q8_0.gguf" })
        {
            foreach (string clip in new[] { SpeechEnvironment.JfkName, SpeechEnvironment.LibriSpeechName })
            {
                cases.Add(file, clip);
            }
        }

        return cases;
    }

    /// <summary>
    /// The GGUF imports to the F32 checkpoint's model: the same <c>conformer_asr.*</c> hyper-parameters (streaming encoder, front end, transducer, language
    /// prompt with the same dictionary) and the same weight names and shapes (transcribe.cpp's file with one LSTM bias per layer).
    /// </summary>
    [Theory]
    [InlineData("nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf")]
    [InlineData("nemotron-3.5-asr-streaming-0.6b.q8_0.gguf")]
    public void ImportMatchesSafetensors(string file)
    {
        string path = SpeechEnvironment.SpeechGguf(file);
        string reference = SpeechEnvironment.HuggingFace(Reference);
        Skip(path, reference, SpeechEnvironment.JfkName);
        var gguf = Import.Gguf.GgufImporter.Open(path);
        var hf = Import.HuggingFace.HuggingFaceImporter.Open(reference);
        try
        {
            const string Prefix = "conformer_asr.";
            var expected = hf.Metadata.Where(e => e.Key.StartsWith(Prefix, StringComparison.Ordinal)).ToDictionary(e => e.Key, e => Text(e.Key, e.Value));
            var actual = gguf.Metadata.Where(e => e.Key.StartsWith(Prefix, StringComparison.Ordinal)).ToDictionary(e => e.Key, e => Text(e.Key, e.Value));
            // NVIDIA's file names one lookahead (train_right_ctx = offline_right_ctx = 3); transcribe.cpp's and the checkpoint all four (#2252).
            const string Lookaheads = Prefix + "encoder.attention.lookaheads";
            Assert.Equal("0,3,6,13", expected[Lookaheads]);
            if (!actual.ContainsKey(Lookaheads))
            {
                expected.Remove(Lookaheads);
            }

            Assert.Equal(expected.OrderBy(e => e.Key, StringComparer.Ordinal), actual.OrderBy(e => e.Key, StringComparer.Ordinal));
            // transcribe.cpp stores the LSTM's two biases as one sum (the input bias); NVIDIA's file keeps both.
            bool folded = !gguf.Weights.ContainsKey("decoder.lstm.0.hidden.bias");
            Assert.Equal(
                hf.Weights.Values.Where(w => !(folded && w.Name.StartsWith("decoder.lstm.", StringComparison.Ordinal) && w.Name.EndsWith(".hidden.bias", StringComparison.Ordinal)))
                    .Select(w => $"{w.Name} {w.Shape}").Order(StringComparer.Ordinal),
                gguf.Weights.Values.Select(w => $"{w.Name} {w.Shape}").Order(StringComparer.Ordinal));
        }
        finally
        {
            foreach (var resource in gguf.OwnedResources.Concat(hf.OwnedResources))
            {
                resource.Dispose();
            }
        }

        // Arrays element by element, numbers invariantly (an int and a long of the same value are the same setting); the prompt dictionary as a set.
        static string Text(string key, object value)
        {
            string text = value is Array array
                ? string.Join(",", array.Cast<object>().Select(v => Convert.ToString(v, System.Globalization.CultureInfo.InvariantCulture)))
                : Convert.ToString(value, System.Globalization.CultureInfo.InvariantCulture)!;
            return key.EndsWith(".prompt.dictionary", StringComparison.Ordinal) ? string.Join(",", text.Split(',').Order(StringComparer.Ordinal)) : text;
        }
    }

    /// <summary>The GGUF's encoder rows (after the language prompt) are within 5 % relative RMS of the F32 checkpoint's.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void EncoderMatchesSafetensors(string file, string clip)
    {
        string path = SpeechEnvironment.SpeechGguf(file);
        string reference = SpeechEnvironment.HuggingFace(Reference);
        Skip(path, reference, clip);
        var samples = WavFile.Read(SpeechEnvironment.Audio(clip)).ConvertTo(16000, 1).Samples.ToArray();
        var expected = Encode(reference, samples, out int expectedRows);
        var actual = Encode(path, samples, out int rows);
        Assert.Equal(expectedRows, rows);
        double error = 0;
        double norm = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            error += (actual[i] - expected[i]) * (double)(actual[i] - expected[i]);
            norm += expected[i] * (double)expected[i];
        }

        double relative = Math.Sqrt(error / norm);
        TestContext.Current.TestOutputHelper?.WriteLine($"{file} {clip}: {rows} encoder rows, relative RMS {relative:G3} against F32");
        Assert.True(relative < 0.05, $"encoder relative RMS {relative:G3} against the F32 checkpoint");
    }

    /// <summary>Offline transcription and live transcription of the GGUF give the F32 checkpoint's offline text.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public async Task TextMatchesSafetensors(string file, string clip)
    {
        string path = SpeechEnvironment.SpeechGguf(file);
        string reference = SpeechEnvironment.HuggingFace(Reference);
        Skip(path, reference, clip);
        var ct = TestContext.Current.CancellationToken;
        var audio = WavFile.Read(SpeechEnvironment.Audio(clip)).ConvertTo(16000, 1);
        string expected;
        // Both files at the 0.32 s streaming chunk, which NVIDIA's file has only and the live transcription below takes.
        await using (var provider = Recognizer(reference))
        {
            var f32 = provider.GetRequiredService<ISpeechRecognizer>();
            ((FrameSpeechRecognizer)f32.GetService(typeof(FrameSpeechRecognizer))!).FileChunkRows = StreamingChunkRows;
            expected = (await f32.TranscribeAsync(audio, null, ct)).Text;
        }

        await using var gguf = Recognizer(path);
        var recognizer = gguf.GetRequiredService<ISpeechRecognizer>();
        var frame = Assert.IsType<FrameSpeechRecognizer>(recognizer.GetService(typeof(FrameSpeechRecognizer)));
        Assert.True(frame.StreamsNatively);
        frame.FileChunkRows = StreamingChunkRows;
        var offline = await recognizer.TranscribeAsync(audio, null, ct);
        var live = new System.Text.StringBuilder();
        var options = new SpeechRecognitionOptions { Live = new LiveTranscriptionOptions { UpdateInterval = TimeSpan.FromMilliseconds(320) } };
        await foreach (var update in recognizer.TranscribeLiveAsync(Pieces(audio.Samples.ToArray(), 5120), options, ct))
        {
            if (update.Kind == SpeechRecognitionUpdateKind.Final)
            {
                live.Append(update.Text);
            }
        }

        TestContext.Current.TestOutputHelper?.WriteLine($"{file} {clip}: F32 \"{expected}\"\n  GGUF offline \"{offline.Text}\"\n  GGUF live \"{live}\"");
        Assert.Equal(expected, offline.Text);
        Assert.Equal(string.Join(" ", expected.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)), live.ToString().Trim());

        static async IAsyncEnumerable<AudioBuffer> Pieces(float[] samples, int piece)
        {
            for (int at = 0; at < samples.Length; at += piece)
            {
                await Task.Yield();
                yield return new AudioBuffer(samples.AsMemory(at, Math.Min(piece, samples.Length - at)), 16000);
            }
        }
    }

    private static float[] Encode(string path, float[] samples, out int rows)
    {
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = SpeechEnvironment.Device("cpu")! }] },
            TestContext.Current.CancellationToken);
        var features = AudioFeatureExtractors.Create(model).Extract(samples);
        using var encoder = new SpeechEncoder(model, WellKnown.HiddenOutput);
        encoder.SelectLanguage(null);
        encoder.ChunkRows = StreamingChunkRows;
        encoder.Encode(features.Values, features.Frames);
        rows = encoder.Rows;
        return encoder.Output.ToArray();
    }

    private static ServiceProvider Recognizer(string path)
        => new ServiceCollection().AddSharplight()
            .AddSpeechRecognizer(o =>
            {
                o.ModelPath = path;
                o.Devices = [new DeviceSlot { Device = SpeechEnvironment.Device("cpu")! }];
            })
            .BuildServiceProvider();

    private static void Skip(string path, string reference, string clip)
    {
        if (!SpeechEnvironment.Available(path, "cpu") || !File.Exists(Path.Combine(reference, "model.safetensors")) || !File.Exists(SpeechEnvironment.Audio(clip)))
        {
            Assert.Skip($"{path}, {reference} or {clip}.wav is missing.");
        }
    }
}
