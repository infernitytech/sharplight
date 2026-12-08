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

    /// <summary>
    /// whisper.cpp's sample gb0 (127 s, five chunks) in one call with the imported chunking (#2251): the cut at 79 s lies in the pause between
    /// "… guardians of our democracy." and "All of us owe them …", where the chunks share no word; the join once took the "of" of both for
    /// one word and dropped "our democracy. All". Every word of the address is there (against its text, Fixtures/gb0.txt: canary-1b-v2 0
    /// word errors of 375, canary-180m-flash 3, e.g. "boosts" for "booths"), and none is doubled at a seam.
    /// </summary>
    /// <param name="file">The model file under <c>~/models/speech-gguf</c>.</param>
    /// <param name="allowed">The word errors allowed against the address's text.</param>
    [Theory]
    [InlineData("canary-180m-flash-Q8_0.gguf", 6)]
    [InlineData("canary-1b-v2-Q8_0.gguf", 3)]
    public async Task Gb0_keeps_the_words_at_a_cut_between_sentences(string file, int allowed)
    {
        string path = SpeechEnvironment.SpeechGguf(file);
        Skip(path, SpeechEnvironment.Gb0Name);
        var ct = TestContext.Current.CancellationToken;
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = SpeechEnvironment.Device("cpu")! }] }, ct);
        using var recognizer = new EncoderDecoderSpeechRecognizer(model);
        Assert.NotNull(recognizer.Chunking);
        string reference = File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "gb0.txt"));
        var result = await recognizer.TranscribeAsync(Audio(Read(SpeechEnvironment.Gb0Name)), new SpeechRecognitionOptions { Language = "en" }, ct);
        int errors = WordErrors(reference, result.Text);
        int words = Keys(result.Text).Length;
        TestContext.Current.TestOutputHelper?.WriteLine($"{errors} word errors, {words} words (reference {Keys(reference).Length}): {result.Text}");
        Assert.Contains("guardians of our democracy all of us owe them", string.Join(' ', Keys(result.Text)));
        Assert.DoesNotMatch(Glued(), result.Text);
        Assert.True(errors <= allowed, $"{errors} word errors (allowed {allowed}): {result.Text}");
        Assert.InRange(words, Keys(reference).Length - allowed, Keys(reference).Length + allowed);
    }

    /// <summary>
    /// Stretches of gb0 (13-24 s, plain speech throughout, each one window) that canary-180m-flash ends at its first token (#2266; NeMo's
    /// own canary-180m-flash as well, so the model, not the port): the empty chunk is decoded again in two at a pause, so its words are there
    /// (against canary-1b-v2 on the same stretch, which hears it whole; the words at the cut and the stretch's edges may differ).
    /// </summary>
    /// <param name="from">The stretch's start in gb0, seconds.</param>
    /// <param name="to">The stretch's end in gb0, seconds.</param>
    [Theory]
    [InlineData(50.95, 71.90)]
    [InlineData(88.55, 110.10)]
    [InlineData(51.40, 64.55)]
    [InlineData(102.70, 116.75)]
    [InlineData(43.80, 67.45)]
    [InlineData(62.50, 79.35)]
    [InlineData(49.30, 62.85)]
    public async Task Gb0_stretch_the_small_model_ends_at_once_keeps_its_words(double from, double to)
    {
        string small = SpeechEnvironment.SpeechGguf("canary-180m-flash-Q8_0.gguf");
        string large = SpeechEnvironment.SpeechGguf("canary-1b-v2-Q8_0.gguf");
        Skip(small, SpeechEnvironment.Gb0Name);
        Skip(large, SpeechEnvironment.Gb0Name);
        var ct = TestContext.Current.CancellationToken;
        var samples = Read(SpeechEnvironment.Gb0Name)[(int)(from * 16000)..(int)(to * 16000)];
        var options = new SpeechRecognitionOptions { Language = "en" };
        string reference;
        using (var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = large, Devices = [new DeviceSlot { Device = SpeechEnvironment.Device("cpu")! }] }, ct))
        using (var recognizer = new EncoderDecoderSpeechRecognizer(model))
        {
            reference = (await recognizer.TranscribeAsync(Audio(samples), options, ct)).Text;
        }

        using var smallModel = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = small, Devices = [new DeviceSlot { Device = SpeechEnvironment.Device("cpu")! }] }, ct);
        using var smallRecognizer = new EncoderDecoderSpeechRecognizer(smallModel);
        var result = await smallRecognizer.TranscribeAsync(Audio(samples), options, ct);
        int errors = WordErrors(reference, result.Text);
        int words = Keys(reference).Length;
        TestContext.Current.TestOutputHelper?.WriteLine($"{errors} word errors of {words}\nreference: {reference}\n180m: {result.Text}");
        Assert.DoesNotMatch(Glued(), result.Text);
        Assert.True(errors <= 3 + (words / 10), $"{errors} word errors of {words}: {result.Text}");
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
