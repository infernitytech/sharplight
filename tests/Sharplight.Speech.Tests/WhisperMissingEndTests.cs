using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// A single ≤ 30 s dictation clip whose last phrase Whisper large-v3-turbo left out (#2888, "missing end"): five phrases of mls-german-4.wav with
/// 4-6 s pauses over a -60 dBFS noise floor (the #2871 synthetic dictation clip d012). Decoded without timestamps, the window ended with
/// end-of-text after "…vielleicht gar in die" and "Fixsternwelt. Freut mich!" was gone. The end of the text is now found by word alignment, and
/// the loud audio after it is decoded in a window of its own, prompted with the text before it. CPU, ~15 s.
/// </summary>
public sealed class WhisperMissingEndTests
{
    private const int Rate = 16000;

    [Theory]
    [InlineData(TimestampGranularity.None)]
    [InlineData(TimestampGranularity.Segment)]
    public async Task TheLastPhraseOfTheClipIsTranscribed(TimestampGranularity granularity)
    {
        string path = Path.Combine(Path.GetDirectoryName(SpeechEnvironment.Jfk)!, "..", "whisper-gguf", "handy-computer", "whisper-large-v3-turbo-Q8_0.gguf");
        string source = SpeechEnvironment.Audio("mls-german-4");
        Assert.SkipUnless(File.Exists(path) && File.Exists(source), "whisper-large-v3-turbo-Q8_0.gguf or mls-german-4.wav missing");
        var speech = WavFile.Read(source).Samples.ToArray();
        // (first sample, end) of each phrase in mls-german-4.wav and the pause after it (samples).
        (int Start, int End, int Pause)[] phrases = [(594400, 669600, 64000), (669600, 721600, 96000), (721600, 748800, 64000), (748800, 790400, 0), (800800, 818400, 0)];
        var clip = new List<float>(new float[17990]);
        foreach (var (start, end, pause) in phrases)
        {
            clip.AddRange(speech.AsSpan(start, end - start));
            clip.AddRange(new float[pause]);
        }

        var samples = clip.ToArray();
        var random = new Random(12);
        for (int i = 0; i < samples.Length; i++)
        {
            // Gaussian noise at -60 dBFS (Box-Muller).
            double u = 1.0 - random.NextDouble();
            samples[i] += (float)(1e-3 * Math.Sqrt(-2 * Math.Log(u)) * Math.Cos(2 * Math.PI * random.NextDouble()));
        }

        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = SpeechEnvironment.Device("cpu")! }] },
            TestContext.Current.CancellationToken);
        using var recognizer = await TestHost.Services.GetRequiredService<TaskClientProvider>().CreateAsync<ISpeechRecognizer>(model, TestContext.Current.CancellationToken);
        var result = await recognizer.TranscribeAsync(new AudioBuffer(samples, Rate, 1), new SpeechRecognitionOptions { Language = "de", Timestamps = granularity },
            TestContext.Current.CancellationToken);

        string words = Words(result.Text);
        Assert.Contains("vielleicht gar in die", words, StringComparison.Ordinal);
        Assert.Contains("sternwelt", words, StringComparison.Ordinal);
        Assert.EndsWith("freut mich", words, StringComparison.Ordinal);
        // Nothing is transcribed twice.
        Assert.Equal(1, CountOf(words, "vielleicht"));
        Assert.Equal(1, CountOf(words, "freut mich"));
    }

    private static int CountOf(string text, string part)
    {
        int count = 0;
        for (int at = text.IndexOf(part, StringComparison.Ordinal); at >= 0; at = text.IndexOf(part, at + part.Length, StringComparison.Ordinal))
        {
            count++;
        }

        return count;
    }

    /// <summary>The lowercase words of a text, without punctuation.</summary>
    private static string Words(string text)
        => string.Join(" ", new string([.. text.ToLowerInvariant().Where(c => char.IsLetterOrDigit(c) || char.IsWhiteSpace(c))])
            .Split(' ', StringSplitOptions.RemoveEmptyEntries));
}
