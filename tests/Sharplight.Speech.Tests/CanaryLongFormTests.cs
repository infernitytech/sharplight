using System.Text.RegularExpressions;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// Canary (no timestamp tokens) on recordings longer than its 30 s window (#1461): chunks cut at quiet points with 1 s of shared audio on
/// either side of each cut, texts joined by aligning the shared words. Spliced recordings against the transcripts of their parts (each one
/// window), on the CPU with canary-1b-v2: no word lost, doubled or glued, across a sweep of hard cuts (no quiet-point search, so cuts land
/// inside words).
/// </summary>
public sealed partial class CanaryLongFormTests
{
    private const string Model = "canary-1b-v2";

    /// <summary>
    /// LibriSpeech (29.4 s) followed by jfk.wav (11 s), cut every <paramref name="chunkSeconds"/> at exactly the limit: the joined text has the
    /// parts' words (compared in lower case without punctuation; at most one word apart, the recognizer may hear a word near a cut differently)
    /// and no two words glued by punctuation.
    /// </summary>
    /// <param name="chunkSeconds">The chunk length.</param>
    [Theory]
    [InlineData(14.0)]
    [InlineData(17.3)]
    [InlineData(20.0)]
    [InlineData(23.7)]
    [InlineData(26.1)]
    public async Task Hard_cuts_lose_no_word(double chunkSeconds)
    {
        string path = SpeechEnvironment.HuggingFace(Model);
        Skip(path, SpeechEnvironment.LibriSpeechName);
        var ct = TestContext.Current.CancellationToken;
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = SpeechEnvironment.Device("cpu")! }] }, ct);
        var libri = Read(SpeechEnvironment.LibriSpeechName);
        var jfk = Read(SpeechEnvironment.JfkName);
        var options = new SpeechRecognitionOptions { Language = "en" };
        using var whole = new EncoderDecoderSpeechRecognizer(model);
        string reference = (await whole.TranscribeAsync(Audio(libri), options, ct)).Text + " " + (await whole.TranscribeAsync(Audio(jfk), options, ct)).Text;

        using var recognizer = new EncoderDecoderSpeechRecognizer(model) { Chunking = Chunking(chunkSeconds, 0, 1) };
        var result = await recognizer.TranscribeAsync(Audio([.. libri, .. jfk]), options, ct);
        using var unmerged = new EncoderDecoderSpeechRecognizer(model) { Chunking = Chunking(chunkSeconds, 0, 0) };
        string before = (await unmerged.TranscribeAsync(Audio([.. libri, .. jfk]), options, ct)).Text;
        int errors = WordErrors(reference, result.Text);
        var output = TestContext.Current.TestOutputHelper;
        output?.WriteLine($"reference: {reference}");
        output?.WriteLine($"merged ({errors} word errors): {result.Text}");
        output?.WriteLine($"without overlap ({WordErrors(reference, before)} word errors): {before}");
        Assert.DoesNotMatch(Glued(), result.Text);
        Assert.True(errors <= 1, $"{errors} word errors at {chunkSeconds} s chunks: {result.Text}");
    }

    /// <summary>
    /// The same splice (40.4 s) with the imported chunking (30 s, cut at the quietest 0.1 s of the last 5 s, 1 s overlap): the parts' words, two
    /// segments, the first ending where the second starts.
    /// </summary>
    [Fact]
    public async Task Imported_chunking_keeps_every_word_once()
    {
        string path = SpeechEnvironment.HuggingFace(Model);
        Skip(path, SpeechEnvironment.LibriSpeechName);
        var ct = TestContext.Current.CancellationToken;
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = SpeechEnvironment.Device("cpu")! }] }, ct);
        var libri = Read(SpeechEnvironment.LibriSpeechName);
        var jfk = Read(SpeechEnvironment.JfkName);
        var options = new SpeechRecognitionOptions { Language = "en" };
        using var recognizer = new EncoderDecoderSpeechRecognizer(model);
        Assert.NotNull(recognizer.Chunking);
        Assert.Equal(16000, recognizer.Chunking.OverlapSamples);
        string reference = (await recognizer.TranscribeAsync(Audio(libri), options, ct)).Text + " " + (await recognizer.TranscribeAsync(Audio(jfk), options, ct)).Text;
        var result = await recognizer.TranscribeAsync(Audio([.. libri, .. jfk]), options, ct);
        int errors = WordErrors(reference, result.Text);
        TestContext.Current.TestOutputHelper?.WriteLine($"reference: {reference}\nmerged ({errors} word errors): {result.Text}");
        Assert.Equal(2, result.Segments.Count);
        Assert.Equal(result.Segments[0].End, result.Segments[1].Start);
        Assert.DoesNotMatch(Glued(), result.Text);
        Assert.True(errors <= 1, $"{errors} word errors: {result.Text}");
    }

    private static WaveformChunking Chunking(double seconds, double search, double overlap) => WaveformChunking.From(new Dictionary<string, object>
    {
        [SpeechKeys.ChunkSeconds] = seconds,
        [SpeechKeys.ChunkSearchSeconds] = search,
        [SpeechKeys.ChunkOverlapSeconds] = overlap,
    }, 16000)!;

    private static float[] Read(string clip) => WavFile.Read(SpeechEnvironment.Audio(clip)).ConvertTo(16000, 1).Samples.ToArray();

    private static AudioBuffer Audio(float[] samples) => new(samples, 16000);

    // The word-level edit distance of two texts, compared in lower case without punctuation ("Mr" and "mister" alike: the recognizer writes
    // either, wherever the chunk starts).
    internal static int WordErrors(string reference, string hypothesis)
    {
        string[] r = Keys(reference);
        string[] h = Keys(hypothesis);
        var row = Enumerable.Range(0, h.Length + 1).ToArray();
        for (int i = 1; i <= r.Length; i++)
        {
            int diagonal = row[0];
            row[0] = i;
            for (int j = 1; j <= h.Length; j++)
            {
                int above = row[j];
                row[j] = Math.Min(Math.Min(row[j] + 1, row[j - 1] + 1), diagonal + (r[i - 1] == h[j - 1] ? 0 : 1));
                diagonal = above;
            }
        }

        return row[h.Length];
    }

    private static string[] Keys(string text)
        => [.. text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Select(OverlapTextMerge.Key).Where(k => k.Length > 0)
            .Select(k => k == "mister" ? "mr" : k)];

    private static void Skip(string path, string clip)
    {
        if (!SpeechEnvironment.Available(path, "cpu") || !File.Exists(SpeechEnvironment.Audio(clip)))
        {
            Assert.Skip($"{path} or {clip}.wav is missing.");
        }
    }

    // Two words glued by sentence punctuation ("database.The"); decimals and abbreviations with digits are not words.
    [GeneratedRegex(@"\p{L}[.!?,;:]\p{L}")]
    internal static partial Regex Glued();
}
