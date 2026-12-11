using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// A single ≤ 30 s dictation clip with pauses (#2871): 3 s of digital silence, obama-45s.wav 15.05-20.30 s, 10 s of silence, 30.10-35.35 s.
/// Whisper large-v3-turbo (as transformers' fp32 checkpoint and transcribe.cpp do) answered it with "President Obama, President Obama, ..."
/// when decoding with timestamp tokens and returned neither passage. Long pauses are now shortened before decoding
/// (<see cref="SilenceCompaction"/>) and a repetitive window is decoded again in the other timestamp mode; both passages come back at the
/// recording's times. CPU, ~20 s.
/// </summary>
public sealed class WhisperPauseTests
{
    private const int Rate = 16000;

    [Theory]
    [InlineData(TimestampGranularity.Segment)]
    [InlineData(TimestampGranularity.None)]
    [InlineData(TimestampGranularity.Word)]
    public async Task BothPassagesAroundALongPauseAreTranscribed(TimestampGranularity granularity)
    {
        string path = Path.Combine(Path.GetDirectoryName(SpeechEnvironment.Jfk)!, "..", "whisper-gguf", "handy-computer", "whisper-large-v3-turbo-Q8_0.gguf");
        string source = SpeechEnvironment.Audio("obama-45s");
        Assert.SkipUnless(File.Exists(path) && File.Exists(source), "whisper-large-v3-turbo-Q8_0.gguf or obama-45s.wav missing");
        var speech = WavFile.Read(source).Samples.ToArray();
        var clip = new float[(13 * Rate) + 84000 + 84000];
        speech.AsSpan(240800, 84000).CopyTo(clip.AsSpan(3 * Rate));
        speech.AsSpan(481600, 84000).CopyTo(clip.AsSpan((13 * Rate) + 84000));
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = SpeechEnvironment.Device("cpu")! }] },
            TestContext.Current.CancellationToken);
        using var recognizer = await TestHost.Services.GetRequiredService<TaskClientProvider>().CreateAsync<ISpeechRecognizer>(model, TestContext.Current.CancellationToken);
        var result = await recognizer.TranscribeAsync(new AudioBuffer(clip, Rate, 1), new SpeechRecognitionOptions { Language = "en", Timestamps = granularity },
            TestContext.Current.CancellationToken);

        string words = Words(result.Text);
        Assert.Contains("my conversations with you the american people in living rooms and schools", words, StringComparison.Ordinal);
        Assert.Contains("kept me going every day i learned from you", words, StringComparison.Ordinal);
        Assert.DoesNotContain("president obama", words, StringComparison.Ordinal);
        if (granularity != TimestampGranularity.None)
        {
            // The second passage starts at 18.25 s of the clip, not where the shortened recording has it (9.75 s).
            var last = result.Segments.Last(s => s.Text.Contains("learned", StringComparison.Ordinal));
            Assert.True(last.End > TimeSpan.FromSeconds(20) && last.End <= TimeSpan.FromSeconds(24.5), $"segment '{last.Text}' ends at {last.End}");
            var first = result.Segments.First(s => s.Text.Contains("conversations", StringComparison.Ordinal));
            Assert.True(first.Start < TimeSpan.FromSeconds(4), $"segment '{first.Text}' starts at {first.Start}");
        }
    }

    /// <summary>The lowercase words of a text, without punctuation.</summary>
    private static string Words(string text)
        => string.Join(" ", new string([.. text.ToLowerInvariant().Where(c => char.IsLetterOrDigit(c) || char.IsWhiteSpace(c))])
            .Split(' ', StringSplitOptions.RemoveEmptyEntries));
}
