using System.Diagnostics;
using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// Live transcription (<see cref="ISpeechRecognizer.TranscribeLiveAsync"/>) of Whisper, which has no streaming form, through the default re-decoding with local
/// agreement: jfk.wav (and three copies of it with a second of silence between them, longer than Whisper's window) arriving in 250 ms buffers gives the whole
/// recording's words, mostly while the audio still runs.
/// </summary>
/// <remarks>
/// The source is paced by the recognizer's passes, not by wall-clock time (#1097): a buffer comes only once every pass the audio before it triggered has run, so each
/// pass sees exactly the audio up to its trigger and "before the audio ended" (<see cref="SpeechRecognitionUpdate.Received"/> is audio time) does not depend on how
/// fast a loaded machine decodes. The earlier pace (four times real time by <c>Task.Delay</c>) let the source run ahead of slow passes on a busy machine, so the
/// first pass took most of the clip and only 1 of 3 finals came before the end. How fast passes run is a benchmark question, not this test's.
/// </remarks>
public sealed class LiveTranscriptionRealTests
{
    private const int Chunk = 4000;

    // How long the paced source waits for one pass before the test fails (a hang guard; a loaded machine decodes a tiny / base pass in well under a second).
    private static readonly TimeSpan PaceTimeout = TimeSpan.FromMinutes(2);

    /// <summary>
    /// The models, how many copies of the clip are streamed and the device (<c>vulkan</c> = the GPU under test, <c>SHARPLIGHT_TEST_PROVIDER</c>; #962: the same words
    /// on a GPU, where the passes run faster but the paced source makes the pass boundaries the CPU's).
    /// </summary>
    public static TheoryData<string, int, string> Cases() => new()
    {
        { "ggml-tiny.en", 1, "cpu" },
        { "ggml-base.en", 1, "cpu" },
        { "ggml-base.en", 3, "cpu" },
        { "ggml-base.en", 1, "vulkan" },
        { "ggml-base.en", 3, "vulkan" },
    };

    /// <summary>
    /// The confirmed words are the whole recording's, and most are confirmed before the audio ends. Up to one word per copy may differ: when two passes over a
    /// window cut mid-sentence both mishear a word ("asked" for "ask"), local agreement confirms it — whether it happens depends on where the passes fall. Words lost or repeated by the bookkeeping are covered exactly by the scripted cases in Core.Tests (LiveTranscriptionTests).
    /// </summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public async Task Whisper_live_gives_the_recordings_words(string name, int copies, string device)
    {
        string path = SpeechEnvironment.WhisperCpp(name);
        if (!SpeechEnvironment.Available(path, device))
        {
            Assert.Skip($"{path}, jfk.wav or the {device} device is missing.");
        }

        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = SpeechEnvironment.Device(device)! }] },
            TestContext.Current.CancellationToken);
        using var inner = (ISpeechRecognizer)new EncoderDecoderSpeechRecognizerFactory().Create(model);
        var recognizer = new PassCountingRecognizer(inner);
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
        var watch = Stopwatch.StartNew();
        await foreach (var update in ((ISpeechRecognizer)recognizer).TranscribeLiveAsync(Chunks(audio, recognizer.SampleRate, recognizer), cancellationToken: TestContext.Current.CancellationToken))
        {
            updates.Add(update);
        }

        var finals = updates.Where(u => u.Kind == SpeechRecognitionUpdateKind.Final).ToList();
        string transcript = string.Concat(finals.Select(f => f.Text));
        string expected = string.Join(" ", Enumerable.Repeat(Words(whole.Text), copies));
        int early = finals.Count(f => f.Received < duration);
        TestContext.Current.TestOutputHelper?.WriteLine($"{name} x{copies} {device}: {finals.Count} final ({early} before the end) / {updates.Count - finals.Count} partial updates, {recognizer.Passes} passes in "
            + $"{watch.Elapsed.TotalSeconds:F1} s for {duration.TotalSeconds:F1} s of audio; latencies "
            + string.Join(", ", finals.Select(f => $"{(f.Received - f.End).TotalSeconds:F1}")) + $"\n{transcript}");
        int errors = Distance(expected.Split(' '), Words(transcript).Split(' '));
        Assert.True(errors <= copies, $"{errors} word errors\nexpected: {expected}\nactual:   {Words(transcript)}");
        Assert.True(early * 2 >= finals.Count, $"{early} of {finals.Count} final updates before the audio ended");
        Assert.Equal("", updates[^1].Text);
    }

    // The audio in 250 ms buffers, paced like a live source whose passes take no time: a buffer comes only once every pass the audio before it triggers has run (a
    // pass starts once UpdateInterval, 1 s, of new audio arrived; LiveTranscription.WaitForAsync). The timeout only turns a hang into a failure.
    private static async IAsyncEnumerable<AudioBuffer> Chunks(float[] samples, int rate, PassCountingRecognizer pace)
    {
        int triggered = 0;
        long passed = 0;
        for (int at = 0; at < samples.Length; at += Chunk)
        {
            if (at - passed >= rate)
            {
                triggered++;
                passed = at;
            }

            var waited = Stopwatch.StartNew();
            while (pace.Passes < triggered)
            {
                if (waited.Elapsed > PaceTimeout)
                {
                    throw new TimeoutException($"pass {triggered} (audio up to {(double)passed / rate} s) did not run within {PaceTimeout}; {pace.Passes} passes ran");
                }

                await Task.Delay(1);
            }

            await Task.Yield();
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

    /// <summary>
    /// Forwards to the Whisper recognizer and counts its passes (<see cref="ISpeechRecognizer.TranscribeAsync"/> calls). It keeps the default
    /// <see cref="ISpeechRecognizer.TranscribeLiveAsync"/>, which the encoder-decoder recognizer uses too, so the live path is the same.
    /// </summary>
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
