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
        Assert.All(finals.Where(f => f.Received < duration), f => Assert.True(f.Received - f.End < TimeSpan.FromSeconds(4), $"latency {f.Received - f.End}"));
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

    // The audio in chunks, paced like a live source: a chunk comes only once the passes the audio before it triggers (one per second of new audio, which arrives a chunk at a time) have run, but for the last two seconds.
    private static async IAsyncEnumerable<AudioBuffer> Chunks(int[] script, int chunk, ScriptedRecognizer pace)
    {
        var samples = Audio(script);
        for (int at = 0; at < samples.Length; at += chunk)
        {
            for (int wait = 0; pace.Passes < (at - (2 * Rate)) / (Rate + chunk) && wait < 500; wait++)
            {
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
    private sealed class ScriptedRecognizer(bool wordTimes) : ISpeechRecognizer
    {
        public TimeSpan LongestPass { get; private set; }

        public int Passes => _passes;

        private volatile int _passes;

        public TaskClientMetadata Metadata { get; } = new(ModelKinds.SpeechRecognition, "scripted", "fake");

        public int SampleRate => Rate;

        public object? GetService(Type serviceType, object? serviceKey = null) => null;

        public async Task<Transcription> TranscribeAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null, CancellationToken cancellationToken = default)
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
                words.Add(new WordTiming((length == Block ? " w" : " x") + id, start, start + TimeSpan.FromSeconds((double)length / Rate)));
            }

            Flush();
            _passes++;
            return new Transcription(string.Concat(segments.Select(s => s.Text)), "en", segments, audio.Duration);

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
