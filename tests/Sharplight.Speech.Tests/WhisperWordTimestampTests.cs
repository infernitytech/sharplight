using Sharplight.Audio;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// Whisper word timestamps (cross-attention alignment heads + dynamic time warping) against the original Whisper's <c>add_word_timestamps</c>
/// on the tokens transformers decodes (fixtures from <c>tools/make_whisper_word_fixtures.py</c>) on jfk.wav and the 29 s LibriSpeech clip,
/// on the CPU and the GPU; long recordings and temperature fallback.
/// </summary>
public sealed class WhisperWordTimestampTests
{
    /// <summary>Allowed difference of a word time: one encoder row (20 ms) plus rounding.</summary>
    private const double RowTolerance = 0.021;

    /// <summary>
    /// Timestamp steps (20 ms each) a GPU may move a segment's closing timestamp by (#1570): the closing timestamp of a window's last
    /// segment, where speech runs on past it, is a close tie between neighbouring timestamp logits that another summation order tips
    /// (whisper-tiny on lavapipe: 51452 instead of 51449). Text tokens, word times and segment times are still checked as before.
    /// </summary>
    private const int ClosingTimestampSteps = 3;

    /// <summary>The checkpoints and devices.</summary>
    public static TheoryData<string, string> Cases()
    {
        var cases = new TheoryData<string, string>();
        foreach (string model in new[] { "whisper-tiny", "whisper-tiny.en", "whisper-base", "whisper-small" })
        {
            cases.Add(model, "cpu");
            cases.Add(model, "vulkan");
        }

        return cases;
    }

    /// <summary>Segments, their tokens and their words match the original Whisper; word times within one encoder row.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public async Task WordsMatchOpenAiWhisper(string name, string device)
    {
        using var model = Load(name, device);
        using var recognizer = (ISpeechRecognizer)new EncoderDecoderSpeechRecognizerFactory().Create(model);
        using var fixture = SpeechEnvironment.Fixture($"words.{name}.json");
        string? language = name.EndsWith(".en", StringComparison.Ordinal) ? null : "en";
        int timestampBegin = TimestampBegin(name);
        int words = 0;
        int exact = 0;
        double worst = 0;
        foreach (var clip in fixture.RootElement.EnumerateObject())
        {
            var options = new SpeechRecognitionOptions { Language = language, Timestamps = TimestampGranularity.Word };
            var result = await recognizer.TranscribeAsync(Clip(clip.Name), options, TestContext.Current.CancellationToken);
            var expected = clip.Value.EnumerateArray().ToArray();
            foreach (var segment in result.Segments)
            {
                TestContext.Current.TestOutputHelper?.WriteLine($"{clip.Name} [{segment.Start.TotalSeconds:F2}-{segment.End.TotalSeconds:F2}] {string.Join(",", segment.Tokens)}: "
                    + string.Join(" ", segment.Words.Select(w => $"{w.Text}[{w.Start.TotalSeconds:F2}-{w.End.TotalSeconds:F2}]")));
            }

            // The reference holds the segments of the clip's first window (LibriSpeech continues in a second one).
            Assert.True(result.Segments.Count >= expected.Length, $"{clip.Name}: {result.Segments.Count} segments, expected at least {expected.Length}");
            for (int s = 0; s < expected.Length; s++)
            {
                var segment = result.Segments[s];
                AssertSegmentTokens(expected[s].GetProperty("tokens").EnumerateArray().Select(t => t.GetInt32()).ToArray(), segment.Tokens, timestampBegin,
                    device == "cpu" ? 0 : ClosingTimestampSteps, $"{clip.Name} segment {s}");
                var expectedWords = expected[s].GetProperty("words").EnumerateArray().ToArray();
                Assert.Equal(expectedWords.Select(w => w.GetProperty("word").GetString()), segment.Words.Select(w => w.Text));
                for (int w = 0; w < expectedWords.Length; w++)
                {
                    double start = Math.Abs(expectedWords[w].GetProperty("start").GetDouble() - segment.Words[w].Start.TotalSeconds);
                    double end = Math.Abs(expectedWords[w].GetProperty("end").GetDouble() - segment.Words[w].End.TotalSeconds);
                    words++;
                    exact += start < 0.005 && end < 0.005 ? 1 : 0;
                    worst = Math.Max(worst, Math.Max(start, end));
                }

                Assert.InRange(segment.Start.TotalSeconds, expected[s].GetProperty("start").GetDouble() - RowTolerance, expected[s].GetProperty("start").GetDouble() + RowTolerance);
                Assert.InRange(segment.End.TotalSeconds, expected[s].GetProperty("end").GetDouble() - RowTolerance, expected[s].GetProperty("end").GetDouble() + RowTolerance);
            }
        }

        TestContext.Current.TestOutputHelper?.WriteLine($"{name} {device}: {exact} of {words} words with identical times, largest difference {worst:F3} s");
        Assert.True(worst <= RowTolerance, $"a word time differs by {worst:F3} s");
        Assert.True(exact >= words * 0.9, $"only {exact} of {words} words have identical times");
    }

    /// <summary>
    /// A recording of two windows (jfk.wav and the LibriSpeech clip, 40 s): every segment has words, in order, inside the recording, and the
    /// second window continues at the first window's last word.
    /// </summary>
    [Theory]
    [InlineData("whisper-tiny", "cpu")]
    [InlineData("whisper-base", "vulkan")]
    public async Task LongRecordingWordsAreOrdered(string name, string device)
    {
        using var model = Load(name, device);
        using var recognizer = (ISpeechRecognizer)new EncoderDecoderSpeechRecognizerFactory().Create(model);
        var audio = Clip("jfk+librispeech");
        var result = await recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { Language = "en", Timestamps = TimestampGranularity.Word },
            TestContext.Current.CancellationToken);
        var words = result.Segments.SelectMany(s => s.Words).ToArray();
        TestContext.Current.TestOutputHelper?.WriteLine(string.Join(" ", words.Select(w => $"{w.Text.Trim()}[{w.Start.TotalSeconds:F2}-{w.End.TotalSeconds:F2}]")));
        Assert.All(result.Segments, s => Assert.NotEmpty(s.Words));
        Assert.Equal(result.Text.Split(' ', StringSplitOptions.RemoveEmptyEntries).Length, words.Length);
        for (int i = 0; i < words.Length; i++)
        {
            Assert.True(words[i].Start <= words[i].End, $"word {i} '{words[i].Text}' ends before it starts");
            Assert.True(i == 0 || words[i - 1].Start <= words[i].Start, $"word {i} '{words[i].Text}' starts before the previous one");
            Assert.True(words[i].End <= audio.Duration + TimeSpan.FromSeconds(0.02), $"word {i} '{words[i].Text}' ends after the recording");
        }

        // The LibriSpeech clip starts at 11 s; its first words must be placed after jfk's last one.
        Assert.Contains(words, w => w.Start.TotalSeconds > 11);
    }

    /// <summary>
    /// Temperature fallback: a clean recording passes the first (greedy) attempt and keeps its tokens; a threshold no result can pass retries
    /// every temperature and, seeded, gives the same result twice.
    /// </summary>
    [Theory]
    [InlineData("whisper-tiny", "cpu")]
    [InlineData("whisper-tiny.en", "vulkan")]
    public async Task TemperatureFallbackRetriesFailedWindows(string name, string device)
    {
        using var model = Load(name, device);
        using var recognizer = (ISpeechRecognizer)new EncoderDecoderSpeechRecognizerFactory().Create(model);
        string? language = name.EndsWith(".en", StringComparison.Ordinal) ? null : "en";
        var audio = WavFile.Read(SpeechEnvironment.Jfk);
        var plain = await recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { Language = language }, TestContext.Current.CancellationToken);
        var passing = await recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions
        {
            Language = language,
            TemperatureFallback = TemperatureFallbackOptions.Whisper,
        }, TestContext.Current.CancellationToken);
        Assert.Equal(plain.Segments.SelectMany(s => s.Tokens), passing.Segments.SelectMany(s => s.Tokens));

        var failing = new SpeechRecognitionOptions
        {
            Language = language,
            Sampling = Llm.SamplingOptions.Greedy with { Seed = 7 },
            TemperatureFallback = new TemperatureFallbackOptions { Temperatures = [0.4f, 1.0f], LogProbabilityThreshold = 1, Candidates = 2 },
        };
        var first = await recognizer.TranscribeAsync(audio, failing, TestContext.Current.CancellationToken);
        var second = await recognizer.TranscribeAsync(audio, failing, TestContext.Current.CancellationToken);
        TestContext.Current.TestOutputHelper?.WriteLine($"{name} {device}: greedy '{plain.Text}', sampled at 1.0 '{first.Text}'");
        Assert.Equal(first.Segments.SelectMany(s => s.Tokens), second.Segments.SelectMany(s => s.Tokens));
        Assert.NotEmpty(first.Text);
    }

    /// <summary>The compression ratio of a text is the reference's (zlib of the UTF-8 bytes).</summary>
    [Fact]
    public void CompressionRatioMatchesReference()
    {
        using var fixture = SpeechEnvironment.Fixture("compression-ratios.json");
        foreach (var entry in fixture.RootElement.EnumerateArray())
        {
            double ratio = EncoderDecoderSpeechRecognizer.CompressionRatio(entry.GetProperty("text").GetString()!);
            double expected = entry.GetProperty("ratio").GetDouble();
            // zlib-ng (.NET) and zlib may pick other matches at the same level; the sizes differ by a few bytes at most.
            Assert.InRange(ratio, expected * 0.95, expected * 1.05);
        }
    }

    /// <summary>Dynamic time warping gives the reference's path (<c>whisper.timing.dtw_cpu</c> on these costs).</summary>
    [Fact]
    public void DtwMatchesReference()
    {
        double[] x =
        [
            1.7886284734303186, 0.43650985051198943, 0.09649746807200862, -1.8634927033644908, -0.27738820251439905, -0.35475897926898675,
            -0.08274148148245977, -0.6270006768238473, -0.04381816897592824, -0.47721803035950267, -1.3138647533626822, 0.8846223804995846,
            0.8813180422075299, 1.7095730636529485, 0.05003364217686021, -0.40467741460089085, -0.5453599476195304, -1.5464773155829683,
            0.9823674342581601, -1.1010676301114757, -1.1850465270201729, -0.20564989942254108, 1.4861483550745902, 0.23671626722691233,
            -1.0237851399264681, -0.7129932001120494, 0.6252449661628293, -0.1605133631869239, -0.76883635031923, -0.23003072227793905,
            0.7450562664053708, 1.9761107831263025, -1.244123328955937, -0.6264169111883692, -0.8037660945765764, -2.4190831731786697,
            -0.9237920216957886, -1.0238757608428377, 1.1239779589574683, -0.1319142328009009, -1.6232854458352473, 0.6466754522701722,
            -0.35627075944674486, -1.7431410369534588, -0.5966496416841992, -0.5885943796882429, -0.8738822977622994, 0.02971381536101662,
            -2.248257767576606, -0.2677618648460562, 1.0131834418864945, 0.8527978409541495, 1.1081874999349925, 1.1193906553188915,
        ];
        var (text, time) = WordAlignment.Dtw(x, 6, 9);
        Assert.Equal([0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 5], text);
        Assert.Equal([0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8], time);
        (text, time) = WordAlignment.Dtw([-1, -1, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, -1, -1], 3, 5);
        Assert.Equal([0, 0, 1, 1, 2, 2, 2], text);
        Assert.Equal([0, 1, 1, 2, 2, 3, 4], time);
    }

    /// <summary>
    /// The segment's tokens are the reference's; with <paramref name="closingSteps"/> &gt; 0 the closing timestamp (the last token, a timestamp
    /// in both) may differ by that many steps, a near-tie of the timestamp logits (#1570). The CPU stays exact.
    /// </summary>
    private static void AssertSegmentTokens(int[] expected, IReadOnlyList<int> actual, int timestampBegin, int closingSteps, string what)
    {
        if (closingSteps > 0 && expected.Length > 0 && expected.Length == actual.Count && expected[^1] >= timestampBegin && actual[^1] >= timestampBegin
            && expected[^1] != actual[^1])
        {
            Assert.Equal(expected[..^1], actual.Take(actual.Count - 1));
            int steps = Math.Abs(actual[^1] - expected[^1]);
            TestContext.Current.TestOutputHelper?.WriteLine($"{what}: closing timestamp {actual[^1]} instead of {expected[^1]} ({steps} steps)");
            Assert.True(steps <= closingSteps, $"{what}: closing timestamp {actual[^1]} instead of {expected[^1]}, {steps} steps apart (at most {closingSteps})");
            return;
        }

        Assert.Equal(expected, actual);
    }

    /// <summary>The id of the first timestamp token (<c>&lt;|0.00|&gt;</c>) in the checkpoint's tokenizer.</summary>
    private static int TimestampBegin(string name)
    {
        using var tokenizer = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(Path.Combine(SpeechEnvironment.HuggingFace(name), "tokenizer.json")));
        return tokenizer.RootElement.GetProperty("added_tokens").EnumerateArray().First(t => t.GetProperty("content").GetString() == "<|0.00|>").GetProperty("id").GetInt32();
    }

    private static AudioBuffer Clip(string name)
    {
        if (name.Contains('+', StringComparison.Ordinal))
        {
            var parts = name.Split('+').Select(Clip).Select(a => a.ConvertTo(16000, 1).Samples.ToArray()).ToArray();
            return new AudioBuffer(parts.SelectMany(p => p).ToArray(), 16000);
        }

        return WavFile.Read(name == "jfk" ? SpeechEnvironment.Jfk : SpeechEnvironment.Audio("librispeech-1272-128104-0004")).ConvertTo(16000, 1);
    }

    private static TaskModel Load(string name, string device)
    {
        string path = SpeechEnvironment.HuggingFace(name);
        if (!SpeechEnvironment.Available(path, device) || !File.Exists(SpeechEnvironment.Audio("librispeech-1272-128104-0004")))
        {
            Assert.Skip($"{path}, the audio clips or the {device} device is missing.");
        }

        return TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = SpeechEnvironment.Device(device)! }] });
    }
}
