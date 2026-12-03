using Sharplight.Audio;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// Long-form Whisper decoding (#942): a recording of six jfk.wav copies (66 s; copies three and six cross the 30 s and 60 s window ends)
/// gives the same text with every timestamp granularity, since windows always advance to their last complete segment. Before #942,
/// <see cref="TimestampGranularity.None"/> jumped whole windows and lost the sentences cut at their ends.
/// </summary>
public sealed class WhisperLongFormTests
{
    private const int Copies = 6;

    /// <summary>The checkpoints (Hugging Face folders and a whisper.cpp file) on the CPU.</summary>
    public static TheoryData<string> Models() => new() { "hf/whisper-tiny", "hf/whisper-base", "whisper.cpp/ggml-base.en" };

    /// <summary>None gives Segment's text, and every copy of the sentence is in the text of each granularity.</summary>
    [Theory]
    [MemberData(nameof(Models))]
    public async Task TextIsTheSameForEveryGranularity(string name)
    {
        using var model = Load(name);
        using var recognizer = (ISpeechRecognizer)new EncoderDecoderSpeechRecognizerFactory().Create(model);
        var audio = Repeated(Copies);
        string? language = name.Contains(".en", StringComparison.Ordinal) ? null : "en";
        var texts = new Dictionary<TimestampGranularity, SpeechRecognitionResult>();
        foreach (var granularity in new[] { TimestampGranularity.Segment, TimestampGranularity.None, TimestampGranularity.Word })
        {
            texts[granularity] = await recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { Language = language, Timestamps = granularity },
                TestContext.Current.CancellationToken);
            TestContext.Current.TestOutputHelper?.WriteLine($"{granularity}: " + string.Join(" | ", texts[granularity].Segments.Select(
                s => $"[{s.Start.TotalSeconds:F2}-{s.End.TotalSeconds:F2}]{s.Text}")));
        }

        string segment = Words(texts[TimestampGranularity.Segment].Text);
        Assert.Equal(segment, Words(texts[TimestampGranularity.None].Text));
        foreach (var result in texts.Values)
        {
            // Word continues at the last word's end (as the reference), so its windows may split differently: only completeness is checked.
            Assert.Equal(Copies, CountOf(Words(result.Text), "what your country can do for you"));
            Assert.Equal(Copies, CountOf(Words(result.Text), "can do for your country"));
        }

        // Without timestamps each window is one segment: in order, inside the recording.
        var none = texts[TimestampGranularity.None].Segments;
        Assert.InRange(none.Count, 3, 4);
        for (int i = 0; i < none.Count; i++)
        {
            Assert.True(none[i].Start < none[i].End);
            Assert.True(i == 0 || none[i - 1].End <= none[i].Start + TimeSpan.FromMilliseconds(1));
        }
    }

    /// <summary>A single window (jfk.wav alone) keeps the plain decoding without timestamps: one segment over the whole clip.</summary>
    [Fact]
    public async Task ShortRecordingStaysOneWindowSegment()
    {
        using var model = Load("hf/whisper-tiny");
        using var recognizer = (ISpeechRecognizer)new EncoderDecoderSpeechRecognizerFactory().Create(model);
        var audio = Repeated(1);
        var result = await recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { Language = "en", Timestamps = TimestampGranularity.None },
            TestContext.Current.CancellationToken);
        var segment = Assert.Single(result.Segments);
        Assert.Equal(TimeSpan.Zero, segment.Start);
        Assert.Equal(1, CountOf(Words(result.Text), "what your country can do for you"));
    }

    private static int CountOf(string text, string phrase)
    {
        int count = 0;
        for (int at = text.IndexOf(phrase, StringComparison.Ordinal); at >= 0; at = text.IndexOf(phrase, at + 1, StringComparison.Ordinal))
        {
            count++;
        }

        return count;
    }

    /// <summary>The lowercase words of a text, without punctuation.</summary>
    private static string Words(string text)
        => string.Join(" ", new string([.. text.ToLowerInvariant().Where(c => char.IsLetterOrDigit(c) || char.IsWhiteSpace(c))])
            .Split(' ', StringSplitOptions.RemoveEmptyEntries));

    private static AudioBuffer Repeated(int copies)
    {
        float[] jfk = WavFile.Read(SpeechEnvironment.Jfk).ConvertTo(16000, 1).Samples.ToArray();
        return new AudioBuffer(Enumerable.Repeat(jfk, copies).SelectMany(s => s).ToArray(), 16000);
    }

    private static TaskModel Load(string name)
    {
        string path = name.StartsWith("hf/", StringComparison.Ordinal)
            ? SpeechEnvironment.HuggingFace(name[3..])
            : SpeechEnvironment.WhisperCpp(name["whisper.cpp/".Length..]);
        if (!SpeechEnvironment.Available(path, "cpu"))
        {
            Assert.Skip($"{path} or jfk.wav is missing.");
        }

        return TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = SpeechEnvironment.Device("cpu")! }] });
    }
}
