using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.RegularExpressions;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// Live transcription of frame recognizers (Parakeet TDT / CTC) through the default re-decoding (<see cref="LiveTranscription.ReDecodeAsync"/>), fed in 32 ms
/// buffers like a microphone, against the offline transcription of the same recording (#1460). Before #1460 each cut started the next pass right at (or after)
/// the confirmed end — mid-speech, where Parakeet drops words or comes back empty — and one empty pass dropped seconds of speech as silence: 15.6 % live WER
/// vs 0.3 % offline on a LibriSpeech chapter.
/// </summary>
/// <remarks>
/// The source is paced by the recognizer's passes, not by wall-clock time (as in <see cref="LiveTranscriptionRealTests"/>): a buffer comes only once every pass the
/// audio before it triggered has run, so the passes see the same audio on every machine.
/// </remarks>
public sealed class LiveReDecodeTests
{
    // 32 ms at 16 kHz.
    private const int Piece = 512;

    private static readonly TimeSpan PaceTimeout = TimeSpan.FromMinutes(2);

    /// <summary>The models and how the clips are joined.</summary>
    public static TheoryData<string, bool> Cases() => new()
    {
        { "parakeet-tdt-0.6b-v3", true },
        { "parakeet-tdt-0.6b-v3", false },
        { "parakeet-ctc-0.6b", true },
        { "parakeet-ctc-0.6b", false },
    };

    /// <summary>
    /// LibriSpeech + jfk + LibriSpeech (70 s), joined with 1.5 s pauses or with their quiet edges trimmed (speech runs into speech, so cuts fall inside speech):
    /// no offline word is lost and none is added (at most one, plus one per 100), at most one in 12 is heard differently (a re-decoded window spells a word its own
    /// way), no words are glued together and no continuation is capitalised inside a sentence.
    /// </summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public async Task Live_text_equals_the_offline_text(string name, bool pauses)
    {
        string path = SpeechEnvironment.HuggingFace(name);
        if (!SpeechEnvironment.Available(path, "cpu") || !File.Exists(SpeechEnvironment.Audio(SpeechEnvironment.LibriSpeechName)))
        {
            Assert.Skip($"{path} or the test audio is missing.");
        }

        var ct = TestContext.Current.CancellationToken;
        await using var provider = Services(path);
        var inner = provider.GetRequiredService<ISpeechRecognizer>();
        var libri = Clip(SpeechEnvironment.LibriSpeechName, trim: !pauses);
        var jfk = Clip(SpeechEnvironment.JfkName, trim: !pauses);
        var gap = new float[pauses ? 24000 : 0];
        float[] audio = [.. libri, .. gap, .. jfk, .. gap, .. libri];

        var whole = await inner.TranscribeAsync(new AudioBuffer(audio, 16000, 1), null, ct);
        var (live, passes) = await LiveAsync(inner, audio, ct);
        string[] offline = FrameWindowingTests.Words(whole.Text);
        string[] heard = FrameWindowingTests.Words(live);
        var (substituted, lost, added) = Edits(offline, heard);
        string report = $"{name} {(pauses ? "pauses" : "abutting")}: of {offline.Length} offline words {lost} lost, {added} added, {substituted} heard differently; "
            + $"{passes} passes\noffline: {whole.Text}\nlive:    {live}";
        TestContext.Current.TestOutputHelper?.WriteLine(report);

        // Lost or repeated words are the seam bugs (#1460); a word heard differently is a re-decoded window's spelling ("mr" / "mister", "linnell's" /
        // "linnille's": the offline text itself differs between the two identical LibriSpeech copies).
        Assert.True(lost + added <= 1 + (offline.Length / 100), report);
        Assert.True(substituted <= offline.Length / 12, report);
        Assert.DoesNotMatch(new Regex(@"\p{Ll}\p{Lu}|[.,;:!?]\p{L}"), live);
        var vocabulary = offline.ToHashSet();
        var glued = heard.Where(w => !vocabulary.Contains(w) && offline.Zip(offline.Skip(1), (a, b) => a + b).Contains(w)).ToList();
        Assert.True(glued.Count == 0, $"glued words: {string.Join(", ", glued)}");
    }

    /// <summary>
    /// Word error rate of live re-decoding and of the offline transcription against the reference text, on the long recordings of
    /// <c>SHARPLIGHT_LONG_SPEECH</c> (LibriSpeech chapters, <c>tools/make_long_librispeech.py</c>; the first <c>SHARPLIGHT_LONG_SPEECH_FILES</c>, default all).
    /// A measurement; it asserts that live re-decoding adds at most 0.5 % absolute (#1460; benchmarks/1460.md).
    /// </summary>
    [Theory]
    [InlineData("parakeet-tdt-0.6b-v3")]
    [InlineData("parakeet-ctc-0.6b")]
    public async Task LongRecordingLiveWer(string name)
    {
        string path = SpeechEnvironment.HuggingFace(name);
        string? directory = Environment.GetEnvironmentVariable("SHARPLIGHT_LONG_SPEECH");
        if (directory is null || !Directory.Exists(directory) || !SpeechEnvironment.Available(path, "cpu"))
        {
            Assert.Skip($"SHARPLIGHT_LONG_SPEECH or {path} is missing.");
        }

        var ct = TestContext.Current.CancellationToken;
        await using var provider = Services(path);
        var inner = provider.GetRequiredService<ISpeechRecognizer>();
        int count = int.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_LONG_SPEECH_FILES"), out int n) ? n : int.MaxValue;
        int words = 0, offlineErrors = 0, liveErrors = 0;
        var report = new StringBuilder();
        foreach (string file in Directory.GetFiles(directory, "*.wav").Order(StringComparer.Ordinal).Take(count))
        {
            var samples = WavFile.Read(file).ConvertTo(16000, 1).Samples.ToArray();
            string[] reference = FrameWindowingTests.Words(File.ReadAllText(Path.ChangeExtension(file, ".txt")));
            var whole = await inner.TranscribeAsync(new AudioBuffer(samples, 16000, 1), null, ct);
            var (live, passes) = await LiveAsync(inner, samples, ct);
            int offline = FrameWindowingTests.Errors(reference, FrameWindowingTests.Words(whole.Text));
            int heard = FrameWindowingTests.Errors(reference, FrameWindowingTests.Words(live));
            words += reference.Length;
            offlineErrors += offline;
            liveErrors += heard;
            report.AppendLine($"{Path.GetFileName(file)} ({samples.Length / 16000.0:F0} s, {reference.Length} words, {passes} passes): offline {offline}, live {heard} errors");
        }

        report.AppendLine($"{name}: offline WER {(double)offlineErrors / words:P2}, live WER {(double)liveErrors / words:P2} ({words} words)");
        TestContext.Current.TestOutputHelper?.WriteLine(report.ToString());
        Assert.True(liveErrors <= offlineErrors + (words * 0.005), report.ToString());
    }

    // Word-level edits from `reference` to `hypothesis` on one shortest path: substitutions, deletions (reference words lost), insertions (words added).
    private static (int Substituted, int Lost, int Added) Edits(string[] reference, string[] hypothesis)
    {
        var cost = new int[reference.Length + 1, hypothesis.Length + 1];
        for (int i = 0; i <= reference.Length; i++)
        {
            cost[i, 0] = i;
        }

        for (int j = 0; j <= hypothesis.Length; j++)
        {
            cost[0, j] = j;
        }

        for (int i = 1; i <= reference.Length; i++)
        {
            for (int j = 1; j <= hypothesis.Length; j++)
            {
                int diagonal = cost[i - 1, j - 1] + (reference[i - 1] == hypothesis[j - 1] ? 0 : 1);
                cost[i, j] = Math.Min(diagonal, Math.Min(cost[i - 1, j], cost[i, j - 1]) + 1);
            }
        }

        int substituted = 0, lost = 0, added = 0;
        for (int i = reference.Length, j = hypothesis.Length; i > 0 || j > 0;)
        {
            if (i > 0 && j > 0 && cost[i, j] == cost[i - 1, j - 1] + (reference[i - 1] == hypothesis[j - 1] ? 0 : 1))
            {
                substituted += reference[i - 1] == hypothesis[j - 1] ? 0 : 1;
                i--;
                j--;
            }
            else if (i > 0 && cost[i, j] == cost[i - 1, j] + 1)
            {
                lost++;
                i--;
            }
            else
            {
                added++;
                j--;
            }
        }

        return (substituted, lost, added);
    }

    private static ServiceProvider Services(string path)
        => new ServiceCollection().AddSharplight()
            .AddSpeechRecognizer(o =>
            {
                o.ModelPath = path;
                o.Devices = [new DeviceSlot { Device = SpeechEnvironment.Device("cpu")! }];
            })
            .BuildServiceProvider();

    // A test clip at 16 kHz; `trim` drops its quiet edges (below 2 % of its peak), so clips joined without a pause run speech into speech.
    private static float[] Clip(string name, bool trim)
    {
        var samples = WavFile.Read(SpeechEnvironment.Audio(name)).ConvertTo(16000, 1).Samples.ToArray();
        if (!trim)
        {
            return samples;
        }

        float threshold = samples.Max(Math.Abs) * 0.02f;
        int start = Array.FindIndex(samples, s => Math.Abs(s) > threshold);
        int end = Array.FindLastIndex(samples, s => Math.Abs(s) > threshold) + 1;
        return samples[start..end];
    }

    // The confirmed text of a live transcription of `samples` and the number of passes it took.
    private static async Task<(string Text, int Passes)> LiveAsync(ISpeechRecognizer inner, float[] samples, CancellationToken cancellationToken)
    {
        var recognizer = new PassCountingRecognizer(inner);
        var text = new StringBuilder();
        await foreach (var update in ((ISpeechRecognizer)recognizer).TranscribeLiveAsync(Chunks(samples, recognizer), null, cancellationToken))
        {
            if (update.Kind == SpeechRecognitionUpdateKind.Final)
            {
                text.Append(update.Text);
            }
        }

        return (text.ToString(), recognizer.Passes);
    }

    // The audio in 32 ms buffers, paced like a live source whose passes take no time: a buffer comes only once every pass the audio before it triggers has run (a
    // pass starts once UpdateInterval, 1 s, of new audio arrived). The timeout only turns a hang into a failure.
    private static async IAsyncEnumerable<AudioBuffer> Chunks(float[] samples, PassCountingRecognizer pace)
    {
        int triggered = 0;
        long passed = 0;
        for (int at = 0; at < samples.Length; at += Piece)
        {
            if (at - passed >= 16000)
            {
                triggered++;
                passed = at;
            }

            var waited = Stopwatch.StartNew();
            while (pace.Passes < triggered)
            {
                if (waited.Elapsed > PaceTimeout)
                {
                    throw new TimeoutException($"pass {triggered} (audio up to {(double)passed / 16000} s) did not run within {PaceTimeout}; {pace.Passes} passes ran");
                }

                await Task.Delay(1);
            }

            await Task.Yield();
            yield return new AudioBuffer(samples.AsMemory(at, Math.Min(Piece, samples.Length - at)), 16000);
        }
    }

    /// <summary>Forwards to a recognizer and counts its passes; it keeps the default <see cref="ISpeechRecognizer.TranscribeLiveAsync"/> (re-decoding).</summary>
    private sealed class PassCountingRecognizer(ISpeechRecognizer inner) : ISpeechRecognizer
    {
        private int _passes;

        public int Passes => Volatile.Read(ref _passes);

        public TaskClientMetadata Metadata => inner.Metadata;

        public int SampleRate => inner.SampleRate;

        public object? GetService(Type serviceType, object? serviceKey = null) => inner.GetService(serviceType, serviceKey);

        public async Task<SpeechRecognitionResult> TranscribeAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null, CancellationToken cancellationToken = default)
        {
            try
            {
                return await inner.TranscribeAsync(audio, options, cancellationToken);
            }
            finally
            {
                Interlocked.Increment(ref _passes);
            }
        }

        public async IAsyncEnumerable<TranscriptionSegment> TranscribeStreamingAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            await foreach (var segment in inner.TranscribeStreamingAsync(audio, options, cancellationToken))
            {
                yield return segment;
            }
        }

        public void Dispose()
        {
        }
    }
}
