using System.Diagnostics;
using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Speech;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Core.Tests.Speech;

/// <summary>
/// The default <see cref="ISpeechRecognizer.TranscribeLiveAsync"/> (re-decoding with local agreement) over a scripted recognizer: every 0.5 s block of audio holds
/// one word (its id is the block's level) or silence, a block cut off at the end of the audio is misheard, and silence separates segments.
/// </summary>
public sealed class LiveTranscriptionTests
{
    private const int Rate = 16000;
    private const int Block = Rate / 2;

    // How long the paced source waits for the recognizer's passes before the test fails (a hang guard: the pace itself is the pass count).
    private static readonly TimeSpan PaceTimeout = TimeSpan.FromSeconds(30);

    /// <summary>The confirmed text is the whole transcript, each word once, and most of it is confirmed while the audio still runs.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Confirmed_text_is_the_transcript_and_arrives_while_audio_runs(bool wordTimes)
    {
        var script = Script(sentences: 10, words: 6);
        using var recognizer = new ScriptedRecognizer(wordTimes);
        var updates = await Collect(((ISpeechRecognizer)recognizer).TranscribeLiveAsync(Chunks(script, Rate * 3 / 10, recognizer), cancellationToken: TestContext.Current.CancellationToken));

        Assert.Equal(Expected(script), Transcript(updates));
        var finals = updates.Where(u => u.Kind == SpeechRecognitionUpdateKind.Final).ToList();
        var duration = TimeSpan.FromSeconds(script.Length * 0.5);
        Assert.True(finals.Count > 5, $"{finals.Count} final updates");
        Assert.True(finals.Count(f => f.Received < duration) > finals.Count / 2, "most text is confirmed before the audio ends");
        Assert.Contains(updates, u => u.Kind == SpeechRecognitionUpdateKind.Partial && u.Text.Length > 0);
        // With the strict pace the latency is the same on every machine (2.1 s at most here); the earlier timing-dependent pace gave 1.8-3.8 s (#1145).
        Assert.All(finals.Where(f => f.Received < duration), f => Assert.True(f.Received - f.End < TimeSpan.FromSeconds(3), $"latency {f.Received - f.End}"));
        Assert.DoesNotContain(finals, f => f.Text.Contains('x', StringComparison.Ordinal));

        // Word times follow the script.
        var words = finals.SelectMany(f => f.Words).ToList();
        int first = Array.FindIndex(script, v => v > 0);
        Assert.Equal(TimeSpan.FromSeconds(first * 0.5), words[0].Start);

        // Passes stay short: pending audio is cut at confirmed segments.
        Assert.True(recognizer.LongestPass <= TimeSpan.FromSeconds(24.5), $"longest pass {recognizer.LongestPass}");
    }

    /// <summary>Speech without pauses (one segment) is cut at confirmed words, so passes stay bounded and no word is lost or repeated.</summary>
    [Fact]
    public async Task Speech_without_pauses_is_cut_at_confirmed_words()
    {
        var script = Enumerable.Range(1, 120).ToArray();
        using var recognizer = new ScriptedRecognizer(wordTimes: true);
        var updates = await Collect(((ISpeechRecognizer)recognizer).TranscribeLiveAsync(Chunks(script, Rate / 4, recognizer), cancellationToken: TestContext.Current.CancellationToken));

        Assert.Equal(Expected(script), Transcript(updates));
        Assert.True(recognizer.LongestPass <= TimeSpan.FromSeconds(24.5), $"longest pass {recognizer.LongestPass}");
    }

    /// <summary>Without agreement every pass's words are confirmed at once, including a word cut off at the end of the audio received so far.</summary>
    [Fact]
    public async Task One_agreement_pass_confirms_at_once()
    {
        var script = Script(sentences: 2, words: 4);
        using var recognizer = new ScriptedRecognizer(wordTimes: true);
        var options = new SpeechRecognitionOptions { Live = new LiveTranscriptionOptions { AgreementPasses = 1, PartialResults = false } };
        var updates = await Collect(((ISpeechRecognizer)recognizer).TranscribeLiveAsync(Chunks(script, Rate, recognizer), options, TestContext.Current.CancellationToken));

        Assert.All(updates, u => Assert.Equal(SpeechRecognitionUpdateKind.Final, u.Kind));
        Assert.Equal(Expected(script), Transcript(updates));
    }

    /// <summary>The partial text is cleared at the end and the last partial update follows the last final one.</summary>
    [Fact]
    public async Task Stream_ends_with_an_empty_partial()
    {
        var script = Script(sentences: 1, words: 5);
        using var recognizer = new ScriptedRecognizer(wordTimes: false);
        var updates = await Collect(((ISpeechRecognizer)recognizer).TranscribeLiveAsync(Chunks(script, Rate / 2, recognizer), cancellationToken: TestContext.Current.CancellationToken));

        Assert.Equal(SpeechRecognitionUpdateKind.Partial, updates[^1].Kind);
        Assert.Equal("", updates[^1].Text);
        Assert.Equal(Expected(script), Transcript(updates));
    }

    /// <summary>
    /// After a word is confirmed, later passes still re-decode it (it stays in the pending audio) and may hear it with another word count — split in two or merged
    /// with its neighbour. The confirmed text is aligned with each pass by time, so every word is still in the transcript exactly once.
    /// </summary>
    [Theory]
    [InlineData(true, "split")]
    [InlineData(false, "split")]
    [InlineData(true, "merge")]
    [InlineData(false, "merge")]
    [InlineData(true, "split-late")]
    [InlineData(false, "merge-late")]
    public async Task Confirmed_words_heard_differently_later_are_not_repeated_or_lost(bool wordTimes, string variant)
    {
        var script = Script(sentences: 1, words: 24);
        Func<int, int, string[]?> hear = variant switch
        {
            // From the fifth pass on, w1 (confirmed by then) is heard as " w" + " 1".
            "split" => (id, pass) => pass >= 4 && id == 1 ? [" w", " 1"] : null,

            // From the fifth pass on, w1 and w2 are heard as one word.
            "merge" => (id, pass) => pass >= 4 && id <= 2 ? id == 1 ? [" w1w2"] : [] : null,

            // The same right behind the confirmed text: w8 / w8 w9 change once they are confirmed (from the eighth pass on).
            "split-late" => (id, pass) => pass >= 7 && id == 8 ? [" w", " 8"] : null,
            _ => (id, pass) => pass >= 7 && id is 8 or 9 ? id == 8 ? [" w8w9"] : [] : null,
        };
        using var recognizer = new ScriptedRecognizer(wordTimes, hear);
        var updates = await Collect(((ISpeechRecognizer)recognizer).TranscribeLiveAsync(Chunks(script, Rate / 4, recognizer), cancellationToken: TestContext.Current.CancellationToken));

        Assert.True(recognizer.Passes >= 9, $"{recognizer.Passes} passes");
        Assert.Equal(Expected(script), Transcript(updates));
        var finals = updates.Where(u => u.Kind == SpeechRecognitionUpdateKind.Final).ToList();
        Assert.Contains(finals, f => f.Received < TimeSpan.FromSeconds(script.Length * 0.5));
    }

    /// <summary>Failures of the audio source reach the consumer.</summary>
    [Fact]
    public async Task Source_failure_surfaces()
    {
        using var recognizer = new ScriptedRecognizer(wordTimes: true);
        await Assert.ThrowsAsync<InvalidOperationException>(() => Collect(((ISpeechRecognizer)recognizer).TranscribeLiveAsync(Failing(), cancellationToken: TestContext.Current.CancellationToken)));

        static async IAsyncEnumerable<AudioBuffer> Failing()
        {
            yield return new AudioBuffer(new float[Rate], Rate);
            await Task.Yield();
            throw new InvalidOperationException("microphone lost");
        }
    }

    /// <summary>Audio at another rate and with two channels is converted.</summary>
    [Fact]
    public async Task Audio_is_converted_to_the_model_rate()
    {
        var script = Script(sentences: 1, words: 3);
        using var recognizer = new ScriptedRecognizer(wordTimes: true);
        var samples = Audio(script);
        var stereo = new float[samples.Length * 2];
        for (int i = 0; i < samples.Length; i++)
        {
            stereo[2 * i] = samples[i];
            stereo[(2 * i) + 1] = samples[i];
        }

        var updates = await Collect(((ISpeechRecognizer)recognizer).TranscribeLiveAsync(One(new AudioBuffer(stereo, Rate, channels: 2)), cancellationToken: TestContext.Current.CancellationToken));
        Assert.Equal(Expected(script), Transcript(updates));

        static async IAsyncEnumerable<AudioBuffer> One(AudioBuffer buffer)
        {
            await Task.Yield();
            yield return buffer;
        }
    }

    // Sentences of numbered words, each followed by a silent block, after a leading silent block.
    private static int[] Script(int sentences, int words)
    {
        var script = new List<int> { 0 };
        int id = 1;
        for (int s = 0; s < sentences; s++)
        {
            for (int w = 0; w < words; w++)
            {
                script.Add(id++);
            }

            script.Add(0);
        }

        return [.. script];
    }

    private static string Expected(int[] script) => string.Join(" ", script.Where(v => v > 0).Select(v => $"w{v}"));

    private static string Transcript(List<SpeechRecognitionUpdate> updates)
        => string.Concat(updates.Where(u => u.Kind == SpeechRecognitionUpdateKind.Final).Select(u => u.Text));

    private static float[] Audio(int[] script)
    {
        var samples = new float[script.Length * Block];
        for (int b = 0; b < script.Length; b++)
        {
            samples.AsSpan(b * Block, Block).Fill(script[b] / 1000f);
        }

        return samples;
    }

    // The audio in chunks, paced like a live source whose passes take no time: a chunk comes only once every pass the audio before it triggers has run (a pass
    // starts once UpdateInterval, 1 s, of new audio arrived), so each pass sees exactly the audio up to its trigger and the update times do not depend on how fast
    // the machine runs the passes. #1145: the earlier pace (wait for (at - 2 s) / (1 s + chunk) passes, at most 500 x Task.Delay(1)) let the source run up to
    // 2 s + 0.3 s per pass ahead; when the first passes started late (a busy thread pool in the whole Core suite, macOS timer coalescing at utility QoS) each
    // pass took in 1.3 s and a final arrived 4 s after its words ("latency 00:00:04"). The timeout only turns a hang into a failure.
    private static async IAsyncEnumerable<AudioBuffer> Chunks(int[] script, int chunk, ScriptedRecognizer pace)
    {
        var samples = Audio(script);
        int triggered = 0;
        long passed = 0;
        for (int at = 0; at < samples.Length; at += chunk)
        {
            if (at - passed >= Rate)
            {
                triggered++;
                passed = at;
            }

            var waited = Stopwatch.StartNew();
            while (pace.Passes < triggered)
            {
                if (waited.Elapsed > PaceTimeout)
                {
                    throw new TimeoutException($"pass {triggered} (audio up to {(double)passed / Rate} s) did not run within {PaceTimeout}; {pace.Passes} passes ran");
                }

                await Task.Delay(1);
            }

            await Task.Yield();
            yield return new AudioBuffer(samples.AsMemory(at, Math.Min(chunk, samples.Length - at)), Rate);
        }
    }

    private static async Task<List<SpeechRecognitionUpdate>> Collect(IAsyncEnumerable<SpeechRecognitionUpdate> updates)
    {
        var list = new List<SpeechRecognitionUpdate>();
        await foreach (var update in updates.WithCancellation(TestContext.Current.CancellationToken))
        {
            list.Add(update);
        }

        return list;
    }

    /// <summary>Hears the scripted words: a whole block is <c>w{id}</c>, a block cut off by the end of the audio <c>x{id}</c>; silent blocks end segments.</summary>
    /// <remarks>
    /// <c>hear</c> (word id, pass index from 0) can replace a whole word with other pieces (sharing its block's time evenly; none: the word is not heard).
    /// </remarks>
    private sealed class ScriptedRecognizer(bool wordTimes, Func<int, int, string[]?>? hear = null) : ISpeechRecognizer
    {
        public TimeSpan LongestPass { get; private set; }

        public int Passes => _passes;

        private volatile int _passes;

        public TaskClientMetadata Metadata { get; } = new(ModelKinds.SpeechRecognition, "scripted", "fake");

        public int SampleRate => Rate;

        public object? GetService(Type serviceType, object? serviceKey = null) => null;

        public async Task<SpeechRecognitionResult> TranscribeAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null, CancellationToken cancellationToken = default)
        {
            await Task.Yield();
            if (audio.Duration > LongestPass)
            {
                LongestPass = audio.Duration;
            }

            var samples = audio.Samples.Span;
            var segments = new List<TranscriptionSegment>();
            var words = new List<WordTiming>();
            for (int b = 0; b * Block < samples.Length; b++)
            {
                int length = Math.Min(Block, samples.Length - (b * Block));
                int id = (int)Math.Round(samples[(b * Block) + (length / 2)] * 1000);
                if (id == 0)
                {
                    Flush();
                    continue;
                }

                var start = TimeSpan.FromSeconds(b * 0.5);
                var span = TimeSpan.FromSeconds((double)length / Rate);
                var pieces = length == Block ? hear?.Invoke(id, _passes) ?? [" w" + id] : [" x" + id];
                for (int p = 0; p < pieces.Length; p++)
                {
                    words.Add(new WordTiming(pieces[p], start + (span * p / pieces.Length), start + (span * (p + 1) / pieces.Length)));
                }
            }

            Flush();
            _passes++;
            return new SpeechRecognitionResult(string.Concat(segments.Select(s => s.Text)), "en", segments, audio.Duration);

            void Flush()
            {
                if (words.Count == 0)
                {
                    return;
                }

                segments.Add(new TranscriptionSegment
                {
                    Start = words[0].Start,
                    End = words[^1].End,
                    Text = string.Concat(words.Select(w => w.Text)),
                    Words = wordTimes ? [.. words] : [],
                });
                words.Clear();
            }
        }

        public async IAsyncEnumerable<TranscriptionSegment> TranscribeStreamingAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            foreach (var segment in (await TranscribeAsync(audio, options, cancellationToken)).Segments)
            {
                yield return segment;
            }
        }

        public void Dispose()
        {
        }
    }
}
