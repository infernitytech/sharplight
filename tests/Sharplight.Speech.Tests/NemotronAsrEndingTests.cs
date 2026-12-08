using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Runtime;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// Recordings that end right after the speech keep their last word and its period (#2252). At the model's 0.32 s streaming chunks (lookahead 3)
/// nemotron-3.5-asr-streaming-0.6b emits the end of the last word and the period too late to have any rows left — "kanni" for "Kanibalova.", "przebu"
/// for "przebudowie.", "dru" for "drużyny.", in transformers and NeMo alike. File transcription takes the longest trained lookahead (13 rows, 1.12 s
/// chunks, transcribe.cpp's offline setting) and live transcription at the default 1 s update interval the same; there the endings are whole.
/// Clips: FLEURS test recordings (CC BY 4.0) cut 50 ms after their last speech, <c>~/models/audio/fleurs-*-cut.wav</c> (artifact
/// <c>models/fleurs-cut-endings-issue-2252.tar.gz</c>).
/// </summary>
public sealed class NemotronAsrEndingTests
{
    /// <summary>The clips, the end their last word must have (with the period; the start of a name may be spelt either way) and the devices.</summary>
    public static TheoryData<string, string, string> Cases()
    {
        var cases = new TheoryData<string, string, string>();
        foreach (var (clip, last) in new[]
        {
            ("fleurs-pl-1768-cut", "przebudowie."),
            ("fleurs-pl-1986-cut", "drużyny."),
            ("fleurs-cs-1970-cut", "balova."),
            ("fleurs-fr-1913-cut", "dements."),
        })
        {
            cases.Add(clip, last, "cpu");
            cases.Add(clip, last, "vulkan");
        }

        return cases;
    }

    /// <summary>File and live transcription (default update interval) end with the whole last word and its period (before #2252: "przebu", "dru", "kanni", "grondements").</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public async Task RecordingEndKeepsTheLastWordAndPeriod(string clip, string last, string device)
    {
        string path = SpeechEnvironment.HuggingFace("nemotron-3.5-asr-streaming-0.6b");
        if (!SpeechEnvironment.Available(path, device) || !File.Exists(SpeechEnvironment.Audio(clip)))
        {
            Assert.Skip($"{path}, {clip}.wav or the {device} device is missing.");
        }

        await using var provider = new ServiceCollection().AddSharplight()
            .AddSpeechRecognizer(o =>
            {
                o.ModelPath = path;
                o.Devices = [new DeviceSlot { Device = SpeechEnvironment.Device(device)! }];
            })
            .BuildServiceProvider();
        var recognizer = provider.GetRequiredService<ISpeechRecognizer>();
        var audio = WavFile.Read(SpeechEnvironment.Audio(clip)).ConvertTo(16000, 1);
        string language = clip.Split('-')[1];
        var file = await recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { Language = language }, TestContext.Current.CancellationToken);
        var live = new System.Text.StringBuilder();
        await foreach (var update in recognizer.TranscribeLiveAsync(Pieces(audio.Samples.ToArray()), new SpeechRecognitionOptions { Language = language },
            TestContext.Current.CancellationToken))
        {
            if (update.Kind == SpeechRecognitionUpdateKind.Final)
            {
                live.Append(update.Text);
            }
        }

        TestContext.Current.TestOutputHelper?.WriteLine($"{clip} {device}: file \"{file.Text}\", live \"{live}\"");
        Assert.EndsWith(last, LastWord(file.Text), StringComparison.Ordinal);
        Assert.EndsWith(last, LastWord(live.ToString()), StringComparison.Ordinal);

        static string LastWord(string text) => text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).LastOrDefault("").ToLowerInvariant();

        static async IAsyncEnumerable<AudioBuffer> Pieces(float[] samples)
        {
            for (int at = 0; at < samples.Length; at += 5120)
            {
                await Task.Yield();
                yield return new AudioBuffer(samples.AsMemory(at, Math.Min(5120, samples.Length - at)), 16000);
            }
        }
    }
}
