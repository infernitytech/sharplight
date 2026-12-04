using System.Diagnostics;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// Buffered streaming of Parakeet Unified (#1465; the transcribe.cpp GGUF <c>parakeet-unified-en-0.6b-Q8_0.gguf</c> of handy-computer/parakeet-unified-en-0.6b-gguf):
/// the GGUF's <c>chunked_limited_with_rc</c> menus give the encoder its window graph, live transcription runs NeMo's buffered streaming loop natively, and its text
/// equals transcribe.cpp's buffered streaming text (<c>transcribe-cli --backend cpu --stream-buf-left-ms 5600 --stream-buf-chunk-ms C --stream-buf-right-ms C</c>,
/// transcribe.cpp 0.5.2, which matches NeMo's <c>speech_to_text_streaming_infer_rnnt.py</c>) at three of the trained (left, chunk, right) geometries. Offline
/// transcription keeps full attention (transcribe.cpp's offline text).
/// </summary>
public sealed class ParakeetUnifiedLiveTests
{
    private const string File = "parakeet-unified-en-0.6b-Q8_0.gguf";

    private const string LibriSpeechOffline = "Linnell's pictures are a sort of upguards and atom paintings, and Mason's exquisite idylls are as national as a jingo poem. "
        + "mister Burkitt Foster's landscapes smile at one much in the same way that mister Carker used to flash his teeth and mister John Collier gives his sitter a "
        + "cheerful slap on the back before he says, like a shampooer in a Turkish bath Next man";

    /// <summary>
    /// transcribe.cpp's texts: offline (interval 0) and buffered streaming with chunk = right context = the interval, and the words the text may differ by. One
    /// case has a near-tie: at row 202 (16.16 s) of the 560 ms stream, the transducer's greedy decoding of transcribe.cpp's own encoder rows (dumped with
    /// <c>TRANSCRIBE_DUMP_DIR</c>, decoded in numpy from the F32 GGUF) emits " Mr" with probability 0.378 against blank; Sharplight's encoder rows (within 1e-3
    /// of transcribe.cpp's in every chunk, F32 and Q8_0) tip it to blank and the next row spells "mister". Every other case is identical.
    /// </summary>
    public static TheoryData<string, int, string, int> Cases() => new()
    {
        { SpeechEnvironment.JfkName, 0, "And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country.", 0 },
        { SpeechEnvironment.JfkName, 1040, "And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country", 0 },
        { SpeechEnvironment.JfkName, 560, "And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country", 0 },
        { SpeechEnvironment.JfkName, 160, "And so, my fellow Americans ask not what your country can do for you. Ask what you can do for your country", 0 },
        { SpeechEnvironment.LibriSpeechName, 0, LibriSpeechOffline, 0 },
        {
            SpeechEnvironment.LibriSpeechName, 1040, "Linnell's pictures are a sort of Upguards and Adam paintings, and Mason's exquisite idylls are as national as a jingo poem. "
            + "Mr. Burkitt Foster's landscapes smile at one much in the same way that Mr Carker used to flash his teeth, and Mr. John Collier gives his sitter a "
            + "cheerful slap on the back before he says, like a shampooer in a Turkish bath, Next man",
            0
        },
        {
            SpeechEnvironment.LibriSpeechName, 560, "Linnell's pictures are a sort of up guards and atom paintings, and Mason's exquisite idylls are as national as a jingo poem. "
            + "mister Burkitt Foster's landscapes smile at one much in the same way that Mr Carker used to flash his teeth, and Mr. John Collier gives his sitter a "
            + "cheerful slap on the back, before he says, like a shampooer in a Turkish bath, Next man",
            1
        },
        {
            SpeechEnvironment.LibriSpeechName, 160, "Linnell's pictures are a sort of up guards and atom paintings, and Mason's exquisite idylls are as national as a jingo poem. "
            + "Mr. Burkitt Foster's landscapes smile at one much in the same way that Mr Carker used to flash his teeth, and Mr. John Collier gives his sitter a "
            + "cheerful slap on the back before he says, like a shampooer in a Turkish bath, Next man",
            0
        },
    };

    /// <summary>The GGUF's menus reach the encoder component, which gets the window graph; the geometry follows the update interval.</summary>
    [Fact]
    public void GgufStreamingMenusGiveTheWindowGraph()
    {
        string path = SpeechEnvironment.SpeechGguf(File);
        if (!System.IO.File.Exists(path))
        {
            Assert.Skip($"{path} is missing.");
        }

        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = SpeechEnvironment.Device("cpu")! }] },
            TestContext.Current.CancellationToken);
        var encoder = model.Description.Component(ModelComponentRoles.Encoder);
        TestContext.Current.TestOutputHelper?.WriteLine($"left {string.Join(',', Menu(encoder, "windowLeft"))}, chunk "
            + $"{string.Join(',', Menu(encoder, "windowChunk"))}, right {string.Join(',', Menu(encoder, "windowRight"))}");
        Assert.Contains(WellKnown.EncodeWindowGraph, encoder.Graphs);
        Assert.Contains(70L, Menu(encoder, "windowLeft"));
        Assert.Equal([1L, 2L, 7L, 13L], Menu(encoder, "windowChunk").Order());
        Assert.False(ConformerStreamEncoder.Supports(model));
    }

    /// <summary>Offline transcription (interval 0) and live transcription with audio arriving in pieces (at eight times real time) give transcribe.cpp's texts.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public async Task TextMatchesTranscribeCpp(string clip, int intervalMs, string expected, int nearTies)
    {
        string path = SpeechEnvironment.SpeechGguf(File);
        if (!SpeechEnvironment.Available(path, "cpu") || !System.IO.File.Exists(SpeechEnvironment.Audio(clip)))
        {
            Assert.Skip($"{path} or {clip}.wav is missing.");
        }

        await using var provider = Provider(path);
        var recognizer = provider.GetRequiredService<ISpeechRecognizer>();
        Assert.True(recognizer.GetService(typeof(FrameSpeechRecognizer)) is FrameSpeechRecognizer { StreamsNatively: true, StreamsBuffered: true });
        var audio = WavFile.Read(SpeechEnvironment.Audio(clip)).ConvertTo(16000, 1);
        if (intervalMs == 0)
        {
            var whole = await recognizer.TranscribeAsync(audio, null, TestContext.Current.CancellationToken);
            Assert.Equal(expected, whole.Text);
            return;
        }

        var options = new SpeechRecognitionOptions { Live = new LiveTranscriptionOptions { UpdateInterval = TimeSpan.FromMilliseconds(intervalMs) } };
        var updates = new List<SpeechRecognitionUpdate>();
        await foreach (var update in recognizer.TranscribeLiveAsync(Pieces(audio.Samples.ToArray(), 2731, 8), options, TestContext.Current.CancellationToken))
        {
            updates.Add(update);
        }

        var finals = updates.Where(u => u.Kind == SpeechRecognitionUpdateKind.Final).ToList();
        string text = string.Concat(finals.Select(f => f.Text));
        var duration = TimeSpan.FromSeconds(audio.Samples.Length / 16000.0);
        TestContext.Current.TestOutputHelper?.WriteLine($"{clip} {intervalMs} ms: {finals.Count} final ({finals.Count(f => f.Received < duration)} before the end) / "
            + $"{updates.Count - finals.Count} partial updates: {text}");
        if (nearTies == 0)
        {
            Assert.Equal(expected, text);
        }
        else
        {
            Assert.InRange(FrameWindowingTests.Errors(FrameWindowingTests.Words(expected), FrameWindowingTests.Words(text)), 0, nearTies);
        }

        Assert.Contains(finals, f => f.Received < duration);
        var words = finals.SelectMany(f => f.Words).ToList();
        for (int i = 1; i < words.Count; i++)
        {
            Assert.True(words[i].Start >= words[i - 1].Start, $"word {i} starts before word {i - 1}");
        }

        Assert.True(words[^1].End <= duration + TimeSpan.FromSeconds(0.1), $"the last word ends at {words[^1].End} after the audio ({duration})");
    }

    /// <summary>
    /// Latency of live transcription on jfk.wav fed in real time in 80 ms buffers (CPU; set <c>SHARPLIGHT_SPEECH_LATENCY=1</c>): per update interval, the wall time
    /// from the start of the audio to the first partial and the first final word, how far finals trail the audio (<c>Received − End</c>), and the process CPU time
    /// per second of audio. A measurement: it asserts nothing about the numbers.
    /// </summary>
    [Fact]
    public async Task LiveLatency()
    {
        string path = SpeechEnvironment.SpeechGguf(File);
        if (Environment.GetEnvironmentVariable("SHARPLIGHT_SPEECH_LATENCY") != "1" || !SpeechEnvironment.Available(path, "cpu"))
        {
            Assert.Skip($"SHARPLIGHT_SPEECH_LATENCY=1 or {path} is missing.");
        }

        var ct = TestContext.Current.CancellationToken;
        await using var provider = Provider(path);
        var recognizer = provider.GetRequiredService<ISpeechRecognizer>();
        var samples = WavFile.Read(SpeechEnvironment.Jfk).ConvertTo(16000, 1).Samples.ToArray();
        double seconds = samples.Length / 16000.0;
        foreach (int intervalMs in new[] { 1040, 560, 160, 80 })
        {
            var options = new SpeechRecognitionOptions { Live = new LiveTranscriptionOptions { UpdateInterval = TimeSpan.FromMilliseconds(intervalMs) } };
            await foreach (var _ in recognizer.TranscribeLiveAsync(Pieces(new float[32000], 1280, 0), options, ct))
            {
            }

            var cpu = Process.GetCurrentProcess().TotalProcessorTime;
            var clock = Stopwatch.StartNew();
            double firstPartial = -1;
            double firstFinal = -1;
            var trail = new List<double>();
            string text = "";
            await foreach (var update in recognizer.TranscribeLiveAsync(Pieces(samples, 1280, 1), options, ct))
            {
                double now = clock.Elapsed.TotalSeconds;
                if (update.Kind == SpeechRecognitionUpdateKind.Partial && update.Text.Trim().Length > 0 && firstPartial < 0)
                {
                    firstPartial = now;
                }

                if (update.Kind == SpeechRecognitionUpdateKind.Final)
                {
                    firstFinal = firstFinal < 0 ? now : firstFinal;
                    trail.Add(Math.Min(now, seconds) - update.End.TotalSeconds);
                    text += update.Text;
                }
            }

            double cpuSeconds = (Process.GetCurrentProcess().TotalProcessorTime - cpu).TotalSeconds;
            TestContext.Current.TestOutputHelper?.WriteLine($"interval {intervalMs} ms: first partial {firstPartial:F2} s, first final {firstFinal:F2} s (first word "
                + $"ends 1.12 s), finals trail the audio by {trail.Average():F2} s on average (max {trail.Max():F2} s), {cpuSeconds / seconds:F3} CPU s per s; {text}");
        }
    }

    private static long[] Menu(ModelComponent component, string key)
        => component.Config.TryGetValue(key, out var value) ? [.. value.EnumerateArray().Select(e => e.GetInt64())] : [];

    private static ServiceProvider Provider(string path) => new ServiceCollection().AddSharplight()
        .AddSpeechRecognizer(o =>
        {
            o.ModelPath = path;
            o.Devices = [new DeviceSlot { Device = SpeechEnvironment.Device("cpu")! }];
        })
        .BuildServiceProvider();

    // The samples in pieces, at `speed` times real time (0: as fast as they are read).
    private static async IAsyncEnumerable<AudioBuffer> Pieces(float[] samples, int piece, double speed)
    {
        var clock = Stopwatch.StartNew();
        for (int at = 0; at < samples.Length; at += piece)
        {
            if (speed > 0)
            {
                double due = Math.Min(at + piece, samples.Length) / 16000.0 / speed;
                double wait = due - clock.Elapsed.TotalSeconds;
                if (wait > 0)
                {
                    await Task.Delay(TimeSpan.FromSeconds(wait));
                }
            }
            else
            {
                await Task.Yield();
            }

            yield return new AudioBuffer(samples.AsMemory(at, Math.Min(piece, samples.Length - at)), 16000);
        }
    }
}
