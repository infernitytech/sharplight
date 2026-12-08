using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// Cache-aware streaming of Nemotron 3.5 ASR (#961): the streaming encoder graph (<see cref="ConformerStreamEncoder"/>) gives the offline encoder's rows chunk
/// by chunk, and live transcription (<see cref="ISpeechRecognizer.TranscribeLiveAsync"/>, natively streamed) gives the offline words with their times. Runs on the
/// real checkpoint (<c>nemotron-3.5-asr-streaming-0.6b</c>) and on <c>tiny-random-nemotron-3.5-asr</c> (random weights in the release's layout with its
/// tokenizer and front end, written by <c>tools/make_tiny_nemotron_asr.py</c>), on the CPU and on the GPU.
/// </summary>
public sealed class NemotronAsrLiveTests
{
    /// <summary>The models, recordings and devices.</summary>
    public static TheoryData<string, string, string> Cases()
    {
        var cases = new TheoryData<string, string, string>();
        foreach (string model in new[] { "tiny-random-nemotron-3.5-asr", "nemotron-3.5-asr-streaming-0.6b" })
        {
            foreach (string clip in new[] { SpeechEnvironment.JfkName, SpeechEnvironment.LibriSpeechName })
            {
                cases.Add(model, clip, "cpu");
                cases.Add(model, clip, "vulkan");
            }
        }

        return cases;
    }

    /// <summary>
    /// The streaming encoder's rows, run by run (one chunk, then several, the last one partial), equal the offline encoder's rows over the whole recording,
    /// at every lookahead the model was trained with (#2252: the real checkpoint has chunks of 1, 4, 7 and 14 rows).
    /// </summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void StreamingEncoderGivesTheOfflineRows(string name, string clip, string device)
    {
        string path = SpeechEnvironment.HuggingFace(name);
        Skip(path, clip, device);
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = SpeechEnvironment.Device(device)! }] }, TestContext.Current.CancellationToken);
        Assert.True(ConformerStreamEncoder.Supports(model));
        var samples = WavFile.Read(SpeechEnvironment.Audio(clip)).ConvertTo(16000, 1).Samples.ToArray();
        var features = AudioFeatureExtractors.Create(model).Extract(samples);
        int frames = Math.Min(features.Frames, samples.Length / 160);
        using var offline = new SpeechEncoder(model, WellKnown.EncoderOutput);
        offline.SelectLanguage(null);
        using var stream = new ConformerStreamEncoder(model, TestContext.Current.CancellationToken);
        Assert.Equal(offline.ChunkChoices, stream.ChunkChoices);
        Assert.Equal(offline.ChunkChoices[^1], offline.ChunkRows);
        if (name.StartsWith("nemotron", StringComparison.Ordinal))
        {
            Assert.Equal([1, 4, 7, 14], stream.ChunkChoices);
            Assert.Equal(4, stream.DefaultChunkRows);
        }

        foreach (int chunkRows in stream.ChunkChoices)
        {
            offline.ChunkRows = chunkRows;
            var window = new float[features.Channels * frames];
            features.CopyWindow(0, frames, window);
            offline.Encode(window, frames);
            var expected = offline.Output.ToArray();
            stream.Reset(chunkRows);
            Assert.Equal(offline.Rows, stream.RowsOf(frames));
            var rows = new List<float>();
            int total = stream.RowsOf(frames);
            int run = 0;
            while (stream.Rows < total)
            {
                // Runs of 1, 2, 3, ... chunks, the last one partial.
                int last = Math.Min(total, Math.Min(stream.RunEnd(total), stream.Rows + (++run * stream.ChunkRows)));
                long start = stream.WindowStart(stream.Rows);
                int count = (int)(Math.Min(frames, stream.FramesFor(last)) - start);
                var part = new float[features.Channels * count];
                features.CopyWindow((int)start, count, part);
                rows.AddRange(stream.Encode(part, count, last, offline.PromptVector()).ToArray());
            }

            Assert.Equal(expected.Length, rows.Count);
            double error = 0;
            double scale = 0;
            for (int i = 0; i < expected.Length; i++)
            {
                error = Math.Max(error, Math.Abs(expected[i] - rows[i]));
                scale = Math.Max(scale, Math.Abs(expected[i]));
            }

            TestContext.Current.TestOutputHelper?.WriteLine($"{name} {clip} {device} chunks of {chunkRows}: {total} rows in {run} runs, max abs error {error:G3} of max abs {scale:G3}");
            Assert.True(error <= 1e-4 * Math.Max(scale, 1), $"chunks of {chunkRows}: streaming rows differ from the offline rows by {error:G3} (max abs {scale:G3})");
        }
    }

    /// <summary>The live chunk is the trained chunk nearest the update interval (#2252): 0.32 s → 4 rows, 1 s (the default) → 14 rows, 0.1 s → 1 row.</summary>
    [Fact]
    public void LiveChunkIsTheChoiceNearestTheUpdateInterval()
    {
        int[] choices = [1, 4, 7, 14];
        Assert.Equal(4, ConformerStreamEncoder.ChooseChunkRows(choices, TimeSpan.FromMilliseconds(320), 0.08));
        Assert.Equal(14, ConformerStreamEncoder.ChooseChunkRows(choices, new LiveTranscriptionOptions().UpdateInterval, 0.08));
        Assert.Equal(1, ConformerStreamEncoder.ChooseChunkRows(choices, TimeSpan.FromMilliseconds(100), 0.08));
        Assert.Equal(7, ConformerStreamEncoder.ChooseChunkRows(choices, TimeSpan.FromMilliseconds(600), 0.08));
        Assert.Equal(4, ConformerStreamEncoder.ChooseChunkRows([4], TimeSpan.FromSeconds(5), 0.08));
    }

    /// <summary>
    /// The end of the stream (#2252): the rows of the final partial chunk are not ready before the end, and at the end all of them are, so the last
    /// run encodes the rows of the last frames (which equal the offline rows, <see cref="StreamingEncoderGivesTheOfflineRows"/>).
    /// </summary>
    [Fact]
    public void FinalPartialChunkIsEncodedAtTheEnd()
    {
        string path = SpeechEnvironment.HuggingFace("tiny-random-nemotron-3.5-asr");
        Skip(path, SpeechEnvironment.JfkName, "cpu");
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = SpeechEnvironment.Device("cpu")! }] }, TestContext.Current.CancellationToken);
        var samples = WavFile.Read(SpeechEnvironment.Jfk).ConvertTo(16000, 1).Samples.ToArray();
        var features = AudioFeatureExtractors.Create(model).Extract(samples);
        using var stream = new ConformerStreamEncoder(model, TestContext.Current.CancellationToken);
        stream.Reset();
        // A frame count whose rows end two rows into a chunk.
        int frames = (int)stream.FramesFor((5 * stream.ChunkRows) + 2);
        int total = stream.RowsOf(frames);
        Assert.NotEqual(0, total % stream.ChunkRows);
        int ready = stream.ReadyRows(frames, end: false);
        Assert.Equal(0, ready % stream.ChunkRows);
        Assert.True(ready < total, $"{ready} rows ready of {total} before the end");
        Assert.Equal(total, stream.ReadyRows(frames, end: true));
        using var offline = new SpeechEncoder(model, WellKnown.EncoderOutput);
        offline.SelectLanguage(null);
        // The whole chunks first, as a live stream runs them before the end, then the final partial chunk alone.
        foreach (int last in new[] { ready, total })
        {
            int first = stream.Rows;
            long start = stream.WindowStart(first);
            int count = (int)(Math.Min(frames, stream.FramesFor(last)) - start);
            var part = new float[features.Channels * count];
            features.CopyWindow((int)start, count, part);
            var rows = stream.Encode(part, count, last, offline.PromptVector());
            Assert.Equal((last - first) * stream.Width, rows.Length);
        }

        Assert.Equal(total, stream.Rows);
    }

    /// <summary>
    /// Live transcription with audio arriving in pieces gives the words and times of the file transcription at the same attention chunk, partly before the
    /// audio ends: at 0.32 s updates the 0.32 s chunk, at the default 1 s the longest (#2252), which file transcription takes anyway.
    /// </summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public async Task LiveTranscriptionGivesTheOfflineWords(string name, string clip, string device)
    {
        string path = SpeechEnvironment.HuggingFace(name);
        Skip(path, clip, device);
        var services = new ServiceCollection().AddSharplight()
            .AddSpeechRecognizer(o =>
            {
                o.ModelPath = path;
                o.Devices = [new DeviceSlot { Device = SpeechEnvironment.Device(device)! }];
            });
        await using var provider = services.BuildServiceProvider();
        var recognizer = provider.GetRequiredService<ISpeechRecognizer>();
        Assert.True(recognizer.GetService(typeof(FrameSpeechRecognizer)) is FrameSpeechRecognizer { StreamsNatively: true });
        var audio = WavFile.Read(SpeechEnvironment.Audio(clip)).ConvertTo(16000, 1);
        var samples = audio.Samples.ToArray();
        var frame = (FrameSpeechRecognizer)recognizer.GetService(typeof(FrameSpeechRecognizer))!;
        var choices = SpeechEncoder.ChunkChoicesOf(((TaskModel)recognizer.GetService(typeof(TaskModel))!).Description.Component(ModelComponentRoles.Encoder));
        foreach (var interval in new[] { TimeSpan.FromMilliseconds(320), new LiveTranscriptionOptions().UpdateInterval })
        {
            frame.FileChunkRows = ConformerStreamEncoder.ChooseChunkRows(choices, interval, 0.08);
            await LiveEqualsFile(recognizer, audio, samples, interval, $"{name} {clip} {device} {interval.TotalSeconds} s (chunks of {frame.FileChunkRows})");
        }
    }

    // Live transcription at the interval against the file transcription (at the live chunk, FileChunkRows).
    private static async Task LiveEqualsFile(ISpeechRecognizer recognizer, AudioBuffer audio, float[] samples, TimeSpan interval, string label)
    {
        var whole = await recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { Timestamps = TimestampGranularity.Word }, TestContext.Current.CancellationToken);
        var options = new SpeechRecognitionOptions { Live = new LiveTranscriptionOptions { UpdateInterval = interval } };
        var updates = new List<SpeechRecognitionUpdate>();
        var progress = new Progress();
        await foreach (var update in recognizer.TranscribeLiveAsync(Pieces(samples, 2731, progress), options, TestContext.Current.CancellationToken))
        {
            updates.Add(update);
            progress.Received = update.Received;
        }

        var finals = updates.Where(u => u.Kind == SpeechRecognitionUpdateKind.Final).ToList();
        var words = finals.SelectMany(f => f.Words).ToList();
        var expected = whole.Segments.SelectMany(s => s.Words).ToList();
        var duration = TimeSpan.FromSeconds(samples.Length / 16000.0);
        TestContext.Current.TestOutputHelper?.WriteLine($"{label}: {finals.Count} final / {updates.Count - finals.Count} partial updates, "
            + $"{finals.Count(f => f.Received < duration)} final before the audio ended; offline: {whole.Text}");
        Assert.Equal(expected.Select(w => w.Text.Trim()), words.Select(w => w.Text.Trim()));
        for (int i = 0; i < words.Count; i++)
        {
            Assert.Equal(expected[i].Start.TotalSeconds, words[i].Start.TotalSeconds, 1e-6);
            Assert.Equal(expected[i].End.TotalSeconds, words[i].End.TotalSeconds, 1e-6);
        }

        Assert.Equal(string.Join(" ", whole.Text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)), string.Concat(finals.Select(f => f.Text)));
        if (words.Count > 2)
        {
            Assert.Contains(finals, f => f.Received < duration);
        }

        static async IAsyncEnumerable<AudioBuffer> Pieces(float[] samples, int piece, Progress progress)
        {
            // At eight times real time, so the model runs while the audio arrives; a model that falls more than 1.5 s of audio behind (a loaded CPU in the
            // nightly runs, #1044) holds the feed for up to 2 s per piece, so updates still come before the audio ends.
            for (int at = 0; at < samples.Length; at += piece)
            {
                await Task.Delay(piece * 1000 / 16000 / 8);
                var held = System.Diagnostics.Stopwatch.StartNew();
                while (at / 16000.0 - progress.Received.TotalSeconds > 1.5 && held.ElapsedMilliseconds < 2000)
                {
                    await Task.Delay(10);
                }

                yield return new AudioBuffer(samples.AsMemory(at, Math.Min(piece, samples.Length - at)), 16000);
            }
        }
    }

    /// <summary>
    /// Time per update of live transcription on the long recordings of <c>SHARPLIGHT_LONG_SPEECH</c> (<c>tools/make_long_librispeech.py</c>; the first
    /// <c>SHARPLIGHT_LONG_SPEECH_FILES</c>, default 1), fed in real time in 320 ms buffers with <c>UpdateInterval</c> 320 ms: the native cache-aware stream
    /// against the default re-decoding (<see cref="LiveTranscription.ReDecodeAsync"/>). Per update: wall time from the arrival of the audio it covers
    /// (<see cref="SpeechRecognitionUpdate.Received"/>) to the update; per final: <c>Received - End</c> (how far the confirmed text trails the audio).
    /// A measurement (#1044, docs/model-support.md "Live transcription"): it asserts only that the native stream's words match the reference about as
    /// well as the offline transcription.
    /// </summary>
    [Theory]
    [InlineData("nemotron-3.5-asr-streaming-0.6b", "cpu")]
    [InlineData("nemotron-3.5-asr-streaming-0.6b", "vulkan")]
    public async Task LongRecordingUpdateLatency(string name, string device)
    {
        string path = SpeechEnvironment.HuggingFace(name);
        string? directory = Environment.GetEnvironmentVariable("SHARPLIGHT_LONG_SPEECH");
        if (directory is null || !Directory.Exists(directory) || !SpeechEnvironment.Available(path, device))
        {
            Assert.Skip($"SHARPLIGHT_LONG_SPEECH, {path} or the {device} device is missing.");
        }

        var ct = TestContext.Current.CancellationToken;
        await using var provider = new ServiceCollection().AddSharplight()
            .AddSpeechRecognizer(o =>
            {
                o.ModelPath = path;
                o.Devices = [new DeviceSlot { Device = SpeechEnvironment.Device(device)! }];
            })
            .BuildServiceProvider();
        var recognizer = provider.GetRequiredService<ISpeechRecognizer>();
        int count = int.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_LONG_SPEECH_FILES"), out int n) ? n : 1;
        var report = new System.Text.StringBuilder();
        var options = new SpeechRecognitionOptions { Live = new LiveTranscriptionOptions { UpdateInterval = TimeSpan.FromMilliseconds(320) } };
        // Warm up both paths (graph compilation, first allocations).
        await recognizer.TranscribeAsync(new AudioBuffer(new float[16000], 16000, 1), null, ct);
        await foreach (var _ in recognizer.TranscribeLiveAsync(Feed(new float[32000], new List<double>(), 0, System.Diagnostics.Stopwatch.StartNew()), options, ct))
        {
        }

        foreach (string file in Directory.GetFiles(directory, "*.wav").Order(StringComparer.Ordinal).Take(count))
        {
            var samples = WavFile.Read(file).ConvertTo(16000, 1).Samples.ToArray();
            string[] reference = FrameWindowingTests.Words(File.ReadAllText(Path.ChangeExtension(file, ".txt")));
            var watch = System.Diagnostics.Stopwatch.StartNew();
            var whole = await recognizer.TranscribeAsync(new AudioBuffer(samples, 16000, 1), null, ct);
            double offlineSeconds = watch.Elapsed.TotalSeconds;
            int offlineErrors = FrameWindowingTests.Errors(reference, FrameWindowingTests.Words(whole.Text));
            report.AppendLine($"{Path.GetFileName(file)} ({samples.Length / 16000.0:F1} s, {reference.Length} words) {name} {device}: offline WER {(double)offlineErrors / reference.Length:P2} in {offlineSeconds:F2} s");
            int nativeErrors = 0;
            foreach (bool native in new[] { true, false })
            {
                var arrivals = new List<double>();
                var clock = System.Diagnostics.Stopwatch.StartNew();
                var feed = Feed(samples, arrivals, 1, clock);
                var stream = native ? recognizer.TranscribeLiveAsync(feed, options, ct) : LiveTranscription.ReDecodeAsync(recognizer, feed, options, ct);
                var delays = new List<double>();
                var lags = new List<double>();
                double firstFinal = double.NaN;
                var text = new System.Text.StringBuilder();
                int updates = 0;
                await foreach (var update in stream)
                {
                    updates++;
                    double now = clock.Elapsed.TotalSeconds;
                    // Arrival time of the buffer that completed the audio the update covers.
                    int index = Math.Max(0, (int)Math.Ceiling(update.Received.TotalSeconds / 0.32) - 1);
                    lock (arrivals)
                    {
                        if (index < arrivals.Count)
                        {
                            delays.Add(now - arrivals[index]);
                        }
                    }

                    if (update.Kind == SpeechRecognitionUpdateKind.Final && update.Words.Count > 0)
                    {
                        text.Append(update.Text);
                        lags.Add((update.Received - update.End).TotalSeconds);
                        firstFinal = double.IsNaN(firstFinal) ? (update.Received - update.Words[0].End).TotalSeconds : firstFinal;
                    }
                }

                int errors = FrameWindowingTests.Errors(reference, FrameWindowingTests.Words(text.ToString()));
                nativeErrors = native ? errors : nativeErrors;
                report.AppendLine($"  {(native ? "native stream" : "re-decoding  ")}: {updates} updates, delay after the audio median {Percentile(delays, 0.5) * 1000:F0} ms, "
                    + $"p90 {Percentile(delays, 0.9) * 1000:F0} ms, max {Percentile(delays, 1) * 1000:F0} ms; final text trails the audio median {Percentile(lags, 0.5):F2} s, "
                    + $"p90 {Percentile(lags, 0.9):F2} s (first word {firstFinal:F2} s); WER {(double)errors / reference.Length:P2}; {clock.Elapsed.TotalSeconds:F1} s");
            }

            Assert.True(nativeErrors <= offlineErrors + (reference.Length / 50) + 2, report.ToString());
        }

        TestContext.Current.TestOutputHelper?.WriteLine(report.ToString());

        // 320 ms buffers at real time (speed 1) or as fast as they are taken (0); each buffer's arrival time on the clock is noted.
        static async IAsyncEnumerable<AudioBuffer> Feed(float[] samples, List<double> arrivals, double speed, System.Diagnostics.Stopwatch clock)
        {
            const int Piece = 5120;
            for (int at = 0, i = 0; at < samples.Length; at += Piece, i++)
            {
                double due = (i + 1) * 0.32 * speed;
                if (due > clock.Elapsed.TotalSeconds)
                {
                    await Task.Delay(TimeSpan.FromSeconds(due - clock.Elapsed.TotalSeconds));
                }

                lock (arrivals)
                {
                    arrivals.Add(clock.Elapsed.TotalSeconds);
                }

                yield return new AudioBuffer(samples.AsMemory(at, Math.Min(Piece, samples.Length - at)), 16000);
            }
        }

        static double Percentile(List<double> values, double p)
        {
            if (values.Count == 0)
            {
                return double.NaN;
            }

            var sorted = values.Order().ToList();
            return sorted[Math.Clamp((int)Math.Ceiling(p * sorted.Count) - 1, 0, sorted.Count - 1)];
        }
    }

    // The audio the live transcription has covered so far (the last update's Received).
    private sealed class Progress
    {
        private long _ticks;

        public TimeSpan Received
        {
            get => TimeSpan.FromTicks(Interlocked.Read(ref _ticks));
            set => Interlocked.Exchange(ref _ticks, value.Ticks);
        }
    }

    private static void Skip(string path, string clip, string device)
    {
        if (!SpeechEnvironment.Available(path, device) || !File.Exists(SpeechEnvironment.Audio(clip)))
        {
            Assert.Skip($"{path}, {clip}.wav or the {device} device is missing.");
        }
    }
}
