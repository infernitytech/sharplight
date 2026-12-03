using Sharplight.Audio;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// Native live transcription of Voxtral Realtime (#1043, <c>CausalAudioSpeechRecognizer.TranscribeLiveAsync</c>): the incremental tower (stem with carried
/// frames, per-layer key / value states) gives the one-pass tower's embedding rows, and the live words (texts and times) equal the whole recording's on
/// jfk.wav and the LibriSpeech clip. Runs on the real checkpoint (<c>~/models/hf/Voxtral-Mini-4B-Realtime-2602</c>) and on a tiny random one from
/// <c>tools/make_tiny_voxtral_realtime.py</c> (<c>~/models/hf/tiny-random-voxtral-realtime</c>, a 24-row attention window), which also streams a
/// recording longer than one window.
/// </summary>
public sealed class VoxtralRealtimeLiveTests
{
    private const string Real = "Voxtral-Mini-4B-Realtime-2602";
    private const string Tiny = "tiny-random-voxtral-realtime";

    /// <summary>The checkpoints, recordings and devices.</summary>
    public static TheoryData<string, string, string> Cases()
    {
        var cases = new TheoryData<string, string, string>();
        foreach (string model in new[] { Tiny, Real })
        {
            foreach (string clip in new[] { SpeechEnvironment.JfkName, SpeechEnvironment.LibriSpeechName })
            {
                cases.Add(model, clip, "cpu");
                cases.Add(model, clip, "vulkan");
            }
        }

        return cases;
    }

    /// <summary>The incremental tower, fed in pieces of odd sizes, gives the one-pass tower's rows.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void IncrementalTowerMatchesOnePass(string model, string clip, string device)
    {
        using var loaded = Load(model, clip, device);
        using var recognizer = new CausalAudioSpeechRecognizer(loaded);
        var samples = WavFile.Read(SpeechEnvironment.Audio(clip)).ConvertTo(recognizer.SampleRate, 1).Samples.ToArray();
        var whole = recognizer.Encode(samples, TestContext.Current.CancellationToken);
        foreach (int piece in new[] { 3331, 16000 })
        {
            var pieces = recognizer.EncodeIncrementally(samples, piece, TestContext.Current.CancellationToken);
            Assert.Equal(whole.Length, pieces.Length);
            double scale = whole.Max(MathF.Abs);
            double error = 0;
            for (int i = 0; i < whole.Length; i++)
            {
                error = Math.Max(error, Math.Abs(whole[i] - pieces[i]));
            }

            TestContext.Current.TestOutputHelper?.WriteLine($"{model} {clip} {device} pieces of {piece}: max abs difference {error:G3} of max abs {scale:G3}");
            // The same ops over the same rows; only the row count of a pass differs (matrix products may block rows differently on a GPU).
            Assert.True(error <= (device == "cpu" ? 1e-5 : 1e-3) * scale, $"max abs difference {error:G3} of {scale:G3}");
        }
    }

    /// <summary>The final live words are the whole recording's (texts and times), the transcript too, and the last update clears the partial text.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public async Task LiveWordsMatchTheWholeRecording(string model, string clip, string device)
    {
        using var loaded = Load(model, clip, device);
        using var recognizer = new CausalAudioSpeechRecognizer(loaded);
        var samples = WavFile.Read(SpeechEnvironment.Audio(clip)).ConvertTo(recognizer.SampleRate, 1).Samples.ToArray();
        await CheckAsync(recognizer, samples, $"{model} {clip} {device}");
    }

    /// <summary>Three copies of the LibriSpeech clip (88 s, two windows) through the tiny model: the windows are cut where the whole recording's are.</summary>
    [Fact]
    public async Task TinyModelStreamsSeveralWindows()
    {
        using var loaded = Load(Tiny, SpeechEnvironment.LibriSpeechName, "cpu");
        using var recognizer = new CausalAudioSpeechRecognizer(loaded);
        var clip = WavFile.Read(SpeechEnvironment.Audio(SpeechEnvironment.LibriSpeechName)).ConvertTo(recognizer.SampleRate, 1).Samples.ToArray();
        await CheckAsync(recognizer, [.. clip, .. clip, .. clip], "tiny x3");
    }

    /// <summary>An <c>.slm</c> package of the tiny model keeps the stem and stream graphs (with their states) and streams like its source.</summary>
    [Fact]
    public async Task TinyPackageStreamsLikeItsSource()
    {
        using var source = Load(Tiny, SpeechEnvironment.JfkName, "cpu");
        string directory = Path.Combine(Path.GetTempPath(), "sharplight-voxtral-live-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string package = Path.Combine(directory, "tiny.slm");
            TestHost.Packages.Convert(SpeechEnvironment.HuggingFace(Tiny), package, cancellationToken: TestContext.Current.CancellationToken);
            using var loaded = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = package, Devices = [new DeviceSlot { Device = SpeechEnvironment.Device("cpu")! }] },
                TestContext.Current.CancellationToken);
            using var recognizer = new CausalAudioSpeechRecognizer(loaded);
            Assert.True(recognizer.StreamsNatively);
            var samples = WavFile.Read(SpeechEnvironment.Jfk).ConvertTo(recognizer.SampleRate, 1).Samples.ToArray();
            using var original = new CausalAudioSpeechRecognizer(source);
            var expected = await original.TranscribeAsync(new AudioBuffer(samples, recognizer.SampleRate), cancellationToken: TestContext.Current.CancellationToken);
            Assert.Equal(expected.Text, (await CheckAsync(recognizer, samples, "tiny package")).Text);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    private static async Task<SpeechRecognitionResult> CheckAsync(CausalAudioSpeechRecognizer recognizer, float[] samples, string label)
    {
        var token = TestContext.Current.CancellationToken;
        var whole = await recognizer.TranscribeAsync(new AudioBuffer(samples, recognizer.SampleRate), cancellationToken: token);
        var expected = whole.Segments.SelectMany(s => s.Words).ToList();
        var updates = new List<SpeechRecognitionUpdate>();
        var options = new SpeechRecognitionOptions { Live = new LiveTranscriptionOptions { UpdateInterval = TimeSpan.FromSeconds(0.4) } };
        await foreach (var update in ((ISpeechRecognizer)recognizer).TranscribeLiveAsync(Chunks(samples, recognizer.SampleRate), options, token))
        {
            updates.Add(update);
        }

        var finals = updates.Where(u => u.Kind == SpeechRecognitionUpdateKind.Final).ToList();
        var words = finals.SelectMany(f => f.Words).ToList();
        string transcript = string.Concat(finals.Select(f => f.Text));
        var duration = TimeSpan.FromSeconds((double)samples.Length / recognizer.SampleRate);
        TestContext.Current.TestOutputHelper?.WriteLine($"{label}: {expected.Count} words, {finals.Count} final ({finals.Count(f => f.Received < duration)} before the end) / "
            + $"{updates.Count - finals.Count} partial updates; latencies {string.Join(", ", finals.Select(f => $"{(f.Received - f.End).TotalSeconds:F2}"))}\n{transcript}");
        Assert.NotEmpty(expected);
        Assert.Equal(expected.Select(w => (w.Text, w.Start, w.End)), words.Select(w => (w.Text, w.Start, w.End)));
        Assert.Equal(whole.Text, transcript);
        Assert.Equal(SpeechRecognitionUpdateKind.Partial, updates[^1].Kind);
        Assert.Equal("", updates[^1].Text);
        return whole;
    }

    private static TaskModel Load(string model, string clip, string device)
    {
        string path = SpeechEnvironment.HuggingFace(model);
        if (!SpeechEnvironment.Available(path, device) || !File.Exists(SpeechEnvironment.Audio(clip)))
        {
            Assert.Skip($"{path}, {clip}.wav or the {device} device is missing.");
        }

        return TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = SpeechEnvironment.Device(device)! }] },
            TestContext.Current.CancellationToken);
    }

    // The audio in 100 ms buffers at four times real time.
    private static async IAsyncEnumerable<AudioBuffer> Chunks(float[] samples, int rate)
    {
        int chunk = rate / 10;
        for (int at = 0; at < samples.Length; at += chunk)
        {
            await Task.Delay(25);
            yield return new AudioBuffer(samples.AsMemory(at, Math.Min(chunk, samples.Length - at)), rate);
        }
    }
}
