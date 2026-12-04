using System.Diagnostics;
using System.Text;
using System.Text.RegularExpressions;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Runtime;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// Recordings longer than a frame recognizer's encoder bound (#941): the window plan of <see cref="FrameWindowing"/>, and through the
/// speech-recognition task client a synthetic long recording (test clips joined so that a word lies on the old hard 30 s cut) whose transcript
/// must be the clips' own transcripts joined, with no word doubled or lost and continuous timestamps. <see cref="LongRecordingWer"/> measures the
/// word error rate of the windowings on joined LibriSpeech chapters (a directory of <c>*.wav</c> + <c>*.txt</c> pairs in
/// <c>SHARPLIGHT_LONG_SPEECH</c>, made by <c>tools/make_long_librispeech.py</c> from LibriSpeech test-clean).
/// </summary>
public sealed class FrameWindowingTests
{
    /// <summary>The hard cuts recognizers made before #941: windows of the encoder bound, back to back, every word kept.</summary>
    private static readonly FrameWindowing s_hardCuts = new() { ContextSeconds = 0, SearchSeconds = 0 };

    /// <summary>GigaAM's Russian example recording (11 s).</summary>
    private const string RussianName = "gigaam-example-ru";

    /// <summary>A recording within the bound is one window that keeps everything.</summary>
    [Fact]
    public void ShortRecordingIsOneWindow()
    {
        var windows = FrameWindowing.Default.Plan(new float[16000 * 20], 16000, 160, 2000, 3000);
        Assert.Equal([new FrameWindow(0, 2000, int.MaxValue, int.MaxValue)], windows);
    }

    /// <summary>The cuts of a long recording lie in its pauses; a window runs the context past its cut, the next starts at it.</summary>
    [Fact]
    public void CutsLieInPausesWithContext()
    {
        const int rate = 16000;
        const int hop = 160;
        const int max = 3000;
        var samples = new float[rate * 100];
        var random = new Random(941);
        for (int i = 0; i < samples.Length; i++)
        {
            samples[i] = (float)(random.NextDouble() - 0.5);
        }

        // Pauses at 25.5-26.0 s and 50.5-51.0 s, inside the search stretches (23-27 s, then from the first cut + 23 s to + 27 s).
        foreach (double pause in new[] { 25.5, 50.5 })
        {
            Array.Clear(samples, (int)(pause * rate), rate / 2);
        }

        int content = samples.Length / hop;
        var windows = FrameWindowing.Default.Plan(samples, rate, hop, content, max);
        Assert.True(windows.Count >= 4);
        Assert.Equal(0, windows[0].Start);
        Assert.Equal(int.MaxValue, windows[^1].Cut);
        Assert.Equal(content, windows[^1].Start + windows[^1].Frames);
        Assert.InRange(windows[0].Cut, 2550, 2600);
        for (int i = 0; i < windows.Count - 1; i++)
        {
            Assert.InRange(windows[i].Frames, 1, max);
            Assert.True(windows[i].Cut + 300 <= windows[i].Start + windows[i].Frames, "a window encodes the context past its cut");
            Assert.Equal(windows[i].Cut, windows[i + 1].Start);
            Assert.Equal(windows[i].Cut + 100, windows[i].Keep);
        }

        int second = windows[1].Cut;
        Assert.InRange(second, 5050, 5100);
    }

    /// <summary>The hard-cut plan reproduces the old windows (back to back at the bound).</summary>
    [Fact]
    public void HardCutsAreBackToBack()
    {
        var windows = s_hardCuts.Plan(new float[16000 * 70], 16000, 160, 7000, 3000);
        Assert.Equal([new FrameWindow(0, 3000, 3000, 3000), new FrameWindow(3000, 3000, 6000, 6000), new FrameWindow(6000, 1000, int.MaxValue, int.MaxValue)], windows);
    }

    /// <summary>
    /// The word merge of two windows (#1257) on synthetic word estimates: the first window hears every word that ends before its end, the
    /// second misses the words in its first 0.3 s (or hears only a fragment of the word on its start, or skips its first 0.3-2 s altogether, as
    /// parakeet-tdt-0.6b-v3 does in a window that starts in speech), and each window's estimate of a word's start and end is off by up to a row.
    /// Across a sweep of keep boundaries through the speech and of estimate errors, every word is kept exactly once.
    /// </summary>
    [Fact]
    public void WordMergeKeepsEveryWordOnce()
    {
        const int row = 8;
        var random = new Random(1257);
        for (int trial = 0; trial < 2000; trial++)
        {
            // Words of 20-60 frames with gaps of 0-20 frames from frame 2000 on; the second window starts at its cut 2700.
            var truth = new List<(long Start, long End, string Key)>();
            long at = 2000;
            while (at < 3600)
            {
                long length = random.Next(20, 61);
                truth.Add((at, at + length, $"w{truth.Count}"));
                at += length + random.Next(0, 21);
            }

            const int cut = 2700;
            int keep = cut + random.Next(60, 160);
            bool fragment = random.Next(2) == 0;
            int deaf = random.Next(3) == 0 ? random.Next(30, 200) : 30;
            var first = Estimates(truth.Where(w => w.End < 2980), random, row);
            var second = Estimates(truth.Where(w => w.Start >= cut + deaf), random, row);
            if (fragment && truth.FirstOrDefault(w => w.Start < cut && w.End > cut) is { Key: not null } across)
            {
                second.Insert(0, new FrameWord(0, 1, cut + random.Next(0, row), across.End, across.Key[..1] + "x"));
            }

            var merge = new FrameWordMerge(25, row);
            var (a, aCount, none) = merge.Keep(first, keep, 3000);
            var (b, bCount, borrowed) = merge.Keep(second, int.MaxValue, 6000);
            Assert.Empty(none);
            string[] merged = [.. first.Skip(a).Take(aCount).Select(w => w.Key), .. borrowed.Select(w => w.Key), .. second.Skip(b).Take(bCount).Select(w => w.Key)];
            string[] expected = [.. truth.Select(w => w.Key)];
            Assert.True(expected.SequenceEqual(merged), $"trial {trial}, keep {keep}: expected {string.Join(" ", expected)}, merged {string.Join(" ", merged)}");
        }
    }

    /// <summary>
    /// The word merge when the next window emits its first words late (#1416: nemotron-3.5-asr-streaming-0.6b, a cache-aware streaming encoder,
    /// wrote "Ask what what you can do" at a cut): the second window's estimates are 26-40 frames late at its start (more than the jitter and
    /// than the gaps between short words), the lag fading over its first 4 s. Every word is still kept exactly once.
    /// </summary>
    [Fact]
    public void WordMergeKeepsEveryWordOnceWhenTheNextWindowIsLate()
    {
        const int row = 8;
        const int cut = 2700;
        var random = new Random(1416);
        for (int trial = 0; trial < 2000; trial++)
        {
            var truth = new List<(long Start, long End, string Key)>();
            long at = 2000;
            while (at < 3600)
            {
                // At least 20 frames, so that the estimates (off by up to a row) keep the words' order, yet a word starts less than the lag after the one before.
                long length = random.Next(20, 61);
                truth.Add((at, at + length, $"w{truth.Count}"));
                at += length + random.Next(0, 21);
            }

            int keep = cut + random.Next(60, 160);
            int lag = random.Next(26, 41);
            var first = Estimates(truth.Where(w => w.End < 2980), random, row);
            var second = Estimates(truth.Where(w => w.Start >= cut + 30), random, row)
                .Select(w => w with { Start = w.Start + Late(w.Start), End = w.End + Late(w.Start) })
                .OrderBy(w => w.Start)
                .ToList();

            var merge = new FrameWordMerge(25, row);
            var (a, aCount, none) = merge.Keep(first, keep, 3000);
            var (b, bCount, borrowed) = merge.Keep(second, int.MaxValue, 6000);
            Assert.Empty(none);
            string[] merged = [.. first.Skip(a).Take(aCount).Select(w => w.Key), .. borrowed.Select(w => w.Key), .. second.Skip(b).Take(bCount).Select(w => w.Key)];
            string[] expected = [.. truth.Select(w => w.Key)];
            Assert.True(expected.SequenceEqual(merged), $"trial {trial}, keep {keep}, lag {lag}: expected {string.Join(" ", expected)}, merged {string.Join(" ", merged)}");

            long Late(long start) => (long)Math.Round(lag * Math.Max(0.0, 1.0 - ((start - cut) / 400.0)));
        }
    }

    // A window's words: start and end each off by up to a row, in order of start.
    private static List<FrameWord> Estimates(IEnumerable<(long Start, long End, string Key)> words, Random random, int row)
        => [.. words.Select((w, i) => new FrameWord(i, 1, Math.Max(0, w.Start + random.Next(-row, row + 1)), w.End + random.Next(-row, row + 1), w.Key))
            .OrderBy(w => w.Start)];

    /// <summary>
    /// A cut swept through speech (#1257: "damit" on the cut was lost): a LibriSpeech utterance after 0-0.6 s of silence (steps of 0.04 s, half a decoder row), then JFK, cut at the
    /// latest point (no quiet-point search), so the cut falls on every stretch of a word in turn. Against the clips' own transcripts joined (the first
    /// with its silence), the windows lose and double no word at the cut (word count within one of the clips', no word twice in a row, at most four
    /// word errors), on CPU.
    /// </summary>
    [Theory]
    [InlineData("parakeet-tdt-0.6b-v3")]
    [InlineData("parakeet-ctc-0.6b")]
    public async Task SweptCutKeepsEveryWordOnce(string name)
    {
        string path = SpeechEnvironment.HuggingFace(name);
        if (!SpeechEnvironment.Available(path, "cpu") || !File.Exists(SpeechEnvironment.Jfk) || !File.Exists(SpeechEnvironment.Audio(SpeechEnvironment.LibriSpeechName)))
        {
            Assert.Skip($"{path} or the recordings are missing.");
        }

        await using var provider = Services(path, "cpu");
        var recognizer = provider.GetRequiredService<ISpeechRecognizer>();
        var frame = Assert.IsType<FrameSpeechRecognizer>(recognizer.GetService(typeof(FrameSpeechRecognizer)));
        var ct = TestContext.Current.CancellationToken;
        var a = WavFile.Read(SpeechEnvironment.Audio(SpeechEnvironment.LibriSpeechName)).ConvertTo(16000, 1).Samples.ToArray();
        var b = WavFile.Read(SpeechEnvironment.Jfk).ConvertTo(16000, 1).Samples.ToArray();
        string textB = await TextAsync(recognizer, b, ct);
        var output = TestContext.Current.TestOutputHelper;
        frame.Windowing = new FrameWindowing { SearchSeconds = 0 };
        try
        {
            var failures = new List<string>();
            for (int step = 0; step <= 15; step++)
            {
                // The silence changes a spelling or two in the first clip, so it is recognized with its silence (one window, 30 s at most).
                float[] shifted = [.. new float[step * 640], .. a];
                string[] expected = Words(string.Join(" ", await TextAsync(recognizer, shifted, ct), textB));
                float[] joined = [.. shifted, .. b];
                var result = await recognizer.TranscribeAsync(new AudioBuffer(joined, 16000, 1), new SpeechRecognitionOptions { Timestamps = TimestampGranularity.Word }, ct);
                string[] words = Words(result.Text);
                int errors = Errors(expected, words);
                var cut = result.Segments.Count > 1 ? result.Segments[1].Words.FirstOrDefault() : null;
                output?.WriteLine($"offset {step * 0.04:F2} s: {result.Segments.Count} segments, {words.Length} words of {expected.Length}, {errors} errors; "
                    + $"segment 1 ends {string.Join("", result.Segments[0].Words.TakeLast(3).Select(w => $"{w.Text}@{w.Start.TotalSeconds:F2}"))}, segment 2 starts {cut?.Text}@{cut?.Start.TotalSeconds:F2}");
                if (result.Segments.Count != 2 || Math.Abs(words.Length - expected.Length) > 1 || Doubled(words) > Doubled(expected) || errors > 4)
                {
                    failures.Add($"offset {step * 0.04:F2} s: expected {string.Join(" ", expected)}\n  windows {result.Text}");
                }
            }

            Assert.True(failures.Count == 0, string.Join("\n", failures));
        }
        finally
        {
            frame.Windowing = FrameWindowing.Default;
        }
    }

    /// <summary>The frame recognizers, devices and the two clips each joins (English models: JFK and LibriSpeech, GigaAM: its Russian example; wav2vec2 reads the waveform itself, one frame per sample).</summary>
    public static TheoryData<string, string, string, string> JoinedCases()
    {
        var cases = new TheoryData<string, string, string, string>();
        foreach (var (model, first, second) in new[]
        {
            ("parakeet-tdt-0.6b-v3", SpeechEnvironment.JfkName, SpeechEnvironment.LibriSpeechName),
            ("parakeet-ctc-0.6b", SpeechEnvironment.JfkName, SpeechEnvironment.LibriSpeechName),
            ("GigaAM-v3-e2e-rnnt", RussianName, RussianName),
            ("GigaAM-v3-ctc", RussianName, RussianName),
            ("GigaAM-v4", RussianName, RussianName),
            ("nemotron-3.5-asr-streaming-0.6b", SpeechEnvironment.JfkName, SpeechEnvironment.LibriSpeechName),
            ("wav2vec2-base-960h", SpeechEnvironment.JfkName, SpeechEnvironment.LibriSpeechName),
        })
        {
            cases.Add(model, "cpu", first, second);
            cases.Add(model, "gpu", first, second);
        }

        return cases;
    }

    /// <summary>
    /// Two clips joined twice (a b a b, 45-81 s), so that the old hard cuts at the encoder bound fall into speech (there parakeet-tdt-0.6b-v3
    /// wrote "as national as As a jingo poem"): against the clips' own transcripts joined, the windows double no word, lose about none (word
    /// count within one per cut), end no sentence at a cut that the next segment continues in lower case ("damit. mit" in the report), stay
    /// near the hard cuts' word errors (context changes a spelling here and there: "mister" / "mr"), and their segment and word times rise.
    /// </summary>
    [Theory]
    [MemberData(nameof(JoinedCases))]
    public async Task JoinedClipsKeepEveryWordOnce(string name, string device, string first, string second)
    {
        string path = SpeechEnvironment.HuggingFace(name);
        if (!SpeechEnvironment.Available(path, device) || !File.Exists(SpeechEnvironment.Audio(first)) || !File.Exists(SpeechEnvironment.Audio(second)))
        {
            Assert.Skip($"{path}, the recordings or the {device} device is missing.");
        }

        await using var provider = Services(path, device);
        var recognizer = provider.GetRequiredService<ISpeechRecognizer>();
        var frame = Assert.IsType<FrameSpeechRecognizer>(recognizer.GetService(typeof(FrameSpeechRecognizer)));
        var ct = TestContext.Current.CancellationToken;
        var a = WavFile.Read(SpeechEnvironment.Audio(first)).ConvertTo(16000, 1).Samples.ToArray();
        var b = WavFile.Read(SpeechEnvironment.Audio(second)).ConvertTo(16000, 1).Samples.ToArray();
        float[] joined = [.. a, .. b, .. a, .. b];
        string textA = await TextAsync(recognizer, a, ct);
        string textB = await TextAsync(recognizer, b, ct);
        string[] expected = Words(string.Join(" ", textA, textB, textA, textB));
        var options = new SpeechRecognitionOptions { Timestamps = TimestampGranularity.Word };
        var result = await recognizer.TranscribeAsync(new AudioBuffer(joined, 16000, 1), options, ct);
        frame.Windowing = s_hardCuts;
        var hard = await recognizer.TranscribeAsync(new AudioBuffer(joined, 16000, 1), options, ct);
        frame.Windowing = FrameWindowing.Default;
        int errors = Errors(expected, Words(result.Text));
        int hardErrors = Errors(expected, Words(hard.Text));
        var output = TestContext.Current.TestOutputHelper;
        output?.WriteLine($"{name} {device} clips:   {string.Join(" ", expected)}");
        output?.WriteLine($"{name} {device} windows: {result.Text}");
        output?.WriteLine($"{name} {device} hard:    {hard.Text}");
        output?.WriteLine($"word errors against the clips: windows {errors}, hard cuts {hardErrors}; segments {string.Join(", ", result.Segments.Select(s => $"{s.Start.TotalSeconds:F2}-{s.End.TotalSeconds:F2}"))}");
        foreach (var segment in result.Segments)
        {
            output?.WriteLine($"segment {segment.Start.TotalSeconds:F2}-{segment.End.TotalSeconds:F2}: "
                + string.Join("", segment.Words.Take(4).Select(w => $"{w.Text}@{w.Start.TotalSeconds:F2}")) + " ... "
                + string.Join("", segment.Words.TakeLast(4).Select(w => $"{w.Text}@{w.Start.TotalSeconds:F2}-{w.End.TotalSeconds:F2}")));
        }

        Assert.True(result.Segments.Count >= 2);
        string[] words = Words(result.Text);
        Assert.True(Doubled(words) <= Doubled(expected), "a word appears twice in a row");
        for (int i = 1; i < result.Segments.Count; i++)
        {
            // "ob ihr damit. mit einverstanden": a sentence ended at the cut that the next window continues in lower case.
            string before = result.Segments[i - 1].Text.TrimEnd();
            string after = result.Segments[i].Text.TrimStart();
            Assert.False(SentenceEnds(before[^1..]) > 0 && after.Length > 0 && char.IsLower(after[0]), $"segment {i - 1} ends a sentence that segment {i} continues");
        }

        // A word lost or doubled at every cut would move the count by the cuts; misrecognitions can move it by about one per window.
        int cuts = result.Segments.Count - 1;
        Assert.InRange(words.Length, expected.Length - cuts, expected.Length + cuts);
        // A sanity bound only (one recording; LongRecordingWer measures the WER): context changes spellings and a window start a word or two.
        Assert.True(errors <= Math.Max(hardErrors + (2 * cuts), expected.Length / 12), $"windows {errors} word errors of {expected.Length}, hard cuts {hardErrors}");
        var times = result.Segments.SelectMany(s => s.Words.Select(w => (w.Start, w.End))).ToList();
        for (int i = 1; i < times.Count; i++)
        {
            Assert.True(times[i].Start >= times[i - 1].Start, $"word {i} starts at {times[i].Start} before word {i - 1} at {times[i - 1].Start}");
        }

        for (int i = 1; i < result.Segments.Count; i++)
        {
            Assert.True(result.Segments[i].Start >= result.Segments[i - 1].End, $"segment {i} starts before segment {i - 1} ends");
        }
    }

    /// <summary>The frame recognizers and devices of the WER measurement.</summary>
    public static TheoryData<string, string> WerCases()
    {
        var cases = new TheoryData<string, string>();
        foreach (string model in new[] { "parakeet-tdt-0.6b-v3", "parakeet-ctc-0.6b", "nemotron-3.5-asr-streaming-0.6b", "wav2vec2-base-960h" })
        {
            cases.Add(model, "cpu");
            cases.Add(model, "gpu");
        }

        return cases;
    }

    /// <summary>
    /// The word error rate and time of the windowings on the long recordings of <c>SHARPLIGHT_LONG_SPEECH</c> (a measurement: it asserts only
    /// that the default windowing is no worse than the hard cuts).
    /// </summary>
    [Theory]
    [MemberData(nameof(WerCases))]
    public async Task LongRecordingWer(string name, string device)
    {
        string path = SpeechEnvironment.HuggingFace(name);
        string? directory = Environment.GetEnvironmentVariable("SHARPLIGHT_LONG_SPEECH");
        if (directory is null || !Directory.Exists(directory) || !SpeechEnvironment.Available(path, device))
        {
            Assert.Skip($"SHARPLIGHT_LONG_SPEECH, {path} or the {device} device is missing.");
        }

        await using var provider = Services(path, device);
        var recognizer = provider.GetRequiredService<ISpeechRecognizer>();
        var frame = Assert.IsType<FrameSpeechRecognizer>(recognizer.GetService(typeof(FrameSpeechRecognizer)));
        var ct = TestContext.Current.CancellationToken;
        var windowings = new (string Name, FrameWindowing Windowing)[]
        {
            ("hard cuts", s_hardCuts),
            ("quiet cut", new FrameWindowing { ContextSeconds = 0 }),
            ("context 1 s", new FrameWindowing { ContextSeconds = 1 }),
            ("context 2 s", new FrameWindowing { ContextSeconds = 2 }),
            ("default (context 3 s, search 4 s, overlap 1 s)", FrameWindowing.Default),
            ("default, no overlap", new FrameWindowing { OverlapSeconds = 0 }),
            ("context 3 s, no search", new FrameWindowing { SearchSeconds = 0 }),
            ("context and lead 2 s", new FrameWindowing { ContextSeconds = 2, LeadSeconds = 2 }),
        };
        // SHARPLIGHT_LONG_SPEECH_OUT: a folder for each transcript's segments; SHARPLIGHT_LONG_SPEECH_FILES: only the first n recordings.
        string? dump = Environment.GetEnvironmentVariable("SHARPLIGHT_LONG_SPEECH_OUT");
        int count = int.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_LONG_SPEECH_FILES"), out int n) ? n : int.MaxValue;
        var files = Directory.GetFiles(directory, "*.wav").Order(StringComparer.Ordinal).Take(count).ToArray();
        var report = new StringBuilder();
        double hardWer = 0, defaultWer = 0;
        await TextAsync(recognizer, new float[16000], ct);
        foreach (var (label, windowing) in windowings)
        {
            frame.Windowing = windowing;
            int errors = 0, words = 0, segments = 0;
            double seconds = 0, audio = 0;
            foreach (string file in files)
            {
                var samples = WavFile.Read(file).ConvertTo(16000, 1).Samples.ToArray();
                string[] reference = Words(File.ReadAllText(Path.ChangeExtension(file, ".txt")));
                var watch = Stopwatch.StartNew();
                var result = await recognizer.TranscribeAsync(new AudioBuffer(samples, 16000, 1), null, ct);
                seconds += watch.Elapsed.TotalSeconds;
                if (dump is not null)
                {
                    File.WriteAllLines(Path.Combine(dump, $"{name}.{Path.GetFileNameWithoutExtension(file)}.{label.Split(' ')[0]}{windowing.ContextSeconds}-{windowing.LeadSeconds}-{windowing.SearchSeconds}-{windowing.OverlapSeconds}.txt"),
                        result.Segments.Select(s => $"{s.Start.TotalSeconds:F2}-{s.End.TotalSeconds:F2} {s.Text}"));
                }

                audio += samples.Length / 16000.0;
                errors += Errors(reference, Words(result.Text));
                words += reference.Length;
                segments += result.Segments.Count;
            }

            double wer = (double)errors / words;
            hardWer = windowing == s_hardCuts ? wer : hardWer;
            defaultWer = windowing == FrameWindowing.Default ? wer : defaultWer;
            report.AppendLine($"{name} {device} {label}: WER {wer:P2} ({errors}/{words}), {segments} windows, {seconds:F1} s for {audio:F0} s");
        }

        frame.Windowing = FrameWindowing.Default;
        TestContext.Current.TestOutputHelper?.WriteLine(report.ToString());
        Assert.True(defaultWer <= hardWer, report.ToString());
    }

    private static ServiceProvider Services(string path, string device)
        => new ServiceCollection().AddSharplight()
            .AddSpeechRecognizer(o =>
            {
                o.ModelPath = path;
                o.Devices = [new DeviceSlot { Device = SpeechEnvironment.Device(device)! }];
            })
            .BuildServiceProvider();

    private static async Task<string> TextAsync(ISpeechRecognizer recognizer, float[] samples, CancellationToken cancellationToken)
        => (await recognizer.TranscribeAsync(new AudioBuffer(samples, 16000, 1), null, cancellationToken)).Text;

    // Lower-case words without punctuation (apostrophes stay).
    internal static string[] Words(string text)
    {
        var cleaned = new StringBuilder(text.Length);
        foreach (char c in text.ToLowerInvariant())
        {
            cleaned.Append(char.IsLetterOrDigit(c) || c == '\'' ? c : ' ');
        }

        return cleaned.ToString().Split(' ', StringSplitOptions.RemoveEmptyEntries);
    }

    // The sentence-final marks of a text (not the period of "Mr." and the like).
    private static int SentenceEnds(string text) => Regex.Count(text, @"(?<!\b(?:Mr|Mrs|Ms|Dr|St))[.?!]", RegexOptions.IgnoreCase);

    // Words equal to the word before them.
    private static int Doubled(string[] words) => Enumerable.Range(1, Math.Max(0, words.Length - 1)).Count(i => words[i] == words[i - 1]);

    // The word-level Levenshtein distance.
    internal static int Errors(string[] reference, string[] hypothesis)
    {
        var previous = new int[hypothesis.Length + 1];
        var current = new int[hypothesis.Length + 1];
        for (int j = 0; j <= hypothesis.Length; j++)
        {
            previous[j] = j;
        }

        for (int i = 1; i <= reference.Length; i++)
        {
            current[0] = i;
            for (int j = 1; j <= hypothesis.Length; j++)
            {
                int substitution = previous[j - 1] + (reference[i - 1] == hypothesis[j - 1] ? 0 : 1);
                current[j] = Math.Min(substitution, Math.Min(previous[j], current[j - 1]) + 1);
            }

            (previous, current) = (current, previous);
        }

        return previous[hypothesis.Length];
    }
}
