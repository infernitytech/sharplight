using Sharplight.Audio;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// Live transcription (<see cref="ISpeechRecognizer.TranscribeLiveAsync"/>) of Whisper, which has no streaming form, through the default re-decoding with local
/// agreement: jfk.wav (and three copies of it with a second of silence between them, longer than Whisper's window) arriving in 250 ms buffers at several times real
/// time gives the whole recording's words, mostly while the audio still runs.
/// </summary>
public sealed class LiveTranscriptionRealTests
{
    private const int Chunk = 4000;

    /// <summary>The models and how many copies of the clip are streamed.</summary>
    public static TheoryData<string, int> Cases() => new() { { "ggml-tiny.en", 1 }, { "ggml-base.en", 1 }, { "ggml-base.en", 3 } };

    /// <summary>
    /// The confirmed words are the whole recording's, and most are confirmed before the audio ends. Up to one word per copy may differ: when two passes over a
    /// window cut mid-sentence both mishear a word ("asked" for "ask"), local agreement confirms it — how often depends on where the passes fall, so on machine
    /// load. Words lost or repeated by the bookkeeping are covered exactly by the scripted cases in Core.Tests (LiveTranscriptionTests).
    /// </summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public async Task Whisper_live_gives_the_recordings_words(string name, int copies)
    {
        string path = SpeechEnvironment.WhisperCpp(name);
        if (!SpeechEnvironment.Available(path, "cpu"))
        {
            Assert.Skip($"{path} or jfk.wav is missing.");
        }

        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = SpeechEnvironment.Device("cpu")! }] },
            TestContext.Current.CancellationToken);
        using var recognizer = (ISpeechRecognizer)new EncoderDecoderSpeechRecognizerFactory().Create(model);
        var clip = WavFile.Read(SpeechEnvironment.Jfk).ConvertTo(recognizer.SampleRate, 1).Samples.ToArray();
        var whole = await recognizer.TranscribeAsync(new AudioBuffer(clip, recognizer.SampleRate), cancellationToken: TestContext.Current.CancellationToken);
        var samples = new List<float>();
        for (int c = 0; c < copies; c++)
        {
            // A second of silence between copies (Whisper may hear a word in trailing silence, as in any short window of it).
            samples.AddRange(new float[c > 0 ? recognizer.SampleRate : 0]);
            samples.AddRange(clip);
        }

        var audio = samples.ToArray();
        var duration = TimeSpan.FromSeconds((double)audio.Length / recognizer.SampleRate);
        var updates = new List<SpeechRecognitionUpdate>();
        var watch = System.Diagnostics.Stopwatch.StartNew();
        await foreach (var update in recognizer.TranscribeLiveAsync(Chunks(audio, recognizer.SampleRate), cancellationToken: TestContext.Current.CancellationToken))
        {
            updates.Add(update);
        }

        var finals = updates.Where(u => u.Kind == SpeechRecognitionUpdateKind.Final).ToList();
        string transcript = string.Concat(finals.Select(f => f.Text));
        string expected = string.Join(" ", Enumerable.Repeat(Words(whole.Text), copies));
        int early = finals.Count(f => f.Received < duration);
        TestContext.Current.TestOutputHelper?.WriteLine($"{name} x{copies}: {finals.Count} final ({early} before the end) / {updates.Count - finals.Count} partial updates in "
            + $"{watch.Elapsed.TotalSeconds:F1} s for {duration.TotalSeconds:F1} s of audio; latencies "
            + string.Join(", ", finals.Select(f => $"{(f.Received - f.End).TotalSeconds:F1}")) + $"\n{transcript}");
        int errors = Distance(expected.Split(' '), Words(transcript).Split(' '));
        Assert.True(errors <= copies, $"{errors} word errors\nexpected: {expected}\nactual:   {Words(transcript)}");
        Assert.True(early * 2 >= finals.Count, $"{early} of {finals.Count} final updates before the audio ended");
        Assert.Equal("", updates[^1].Text);
    }

    // The audio in 250 ms buffers at four times real time.
    private static async IAsyncEnumerable<AudioBuffer> Chunks(float[] samples, int rate)
    {
        for (int at = 0; at < samples.Length; at += Chunk)
        {
            await Task.Delay(Chunk * 1000 / rate / 4);
            yield return new AudioBuffer(samples.AsMemory(at, Math.Min(Chunk, samples.Length - at)), rate);
        }
    }

    // Word-level edit distance.
    private static int Distance(string[] a, string[] b)
    {
        var row = Enumerable.Range(0, b.Length + 1).ToArray();
        for (int i = 1; i <= a.Length; i++)
        {
            int diagonal = row[0];
            row[0] = i;
            for (int j = 1; j <= b.Length; j++)
            {
                int above = row[j];
                row[j] = Math.Min(Math.Min(row[j] + 1, row[j - 1] + 1), diagonal + (a[i - 1] == b[j - 1] ? 0 : 1));
                diagonal = above;
            }
        }

        return row[b.Length];
    }

    private static string Words(string text)
        => string.Join(" ", new string([.. text.ToLowerInvariant().Where(c => char.IsLetterOrDigit(c) || char.IsWhiteSpace(c))])
            .Split(' ', StringSplitOptions.RemoveEmptyEntries));
}
