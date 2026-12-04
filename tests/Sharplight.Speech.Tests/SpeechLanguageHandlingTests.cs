using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Runtime;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// Language handling of real recognizers on the CPU (#1462): Canary cannot detect the language and fails a request without one instead of
/// assuming English (unless it translates), takes BCP-47 locales ("en-US", "de_DE") for its codes and reports its capability; Nemotron ASR
/// streaming detects the language and maps locales and bare codes to the same prompt; an English-only Whisper needs no language.
/// </summary>
public sealed class SpeechLanguageHandlingTests
{
    private const string Expected = "ask not what your country can do for you";

    private static (ServiceProvider Provider, ISpeechRecognizer Recognizer) Load(string name)
    {
        string path = SpeechEnvironment.HuggingFace(name);
        if (!SpeechEnvironment.Available(path, "cpu"))
        {
            Assert.Skip($"{path} or jfk.wav is missing.");
        }

        var provider = new ServiceCollection().AddSharplight().AddSpeechRecognizer(o =>
        {
            o.ModelPath = path;
            o.Devices = [new DeviceSlot { Device = SpeechEnvironment.Device("cpu")! }];
        }).BuildServiceProvider();
        return (provider, provider.GetRequiredService<ISpeechRecognizer>());
    }

    /// <summary>Canary needs a language: none fails with the supported list, "en-US" / "EN" work like "en", translating needs none.</summary>
    [Fact]
    public async Task Canary_needs_a_language_and_takes_locales()
    {
        var (provider, recognizer) = Load("canary-1b-v2");
        await using var _ = provider;
        var ct = TestContext.Current.CancellationToken;
        Assert.False(recognizer.CanDetectLanguage);
        Assert.True(recognizer.RequiresLanguage);
        Assert.Contains("de", recognizer.SupportedLanguages);
        Assert.Contains("en", recognizer.SupportedLanguages);

        // The load-time warm-up (#1463) names a language for such models instead of failing the load.
        Assert.Equal("en", SpeechRecognizerWarmUp.Options(recognizer)?.Language);
        await SpeechRecognizerWarmUp.RunAsync(recognizer, ct);

        var audio = WavFile.Read(SpeechEnvironment.Jfk);
        var error = await Assert.ThrowsAsync<ArgumentException>(() => recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions(), ct));
        Assert.Contains("needs one", error.Message, StringComparison.Ordinal);
        Assert.Contains("de", error.Message, StringComparison.Ordinal);
        await Assert.ThrowsAsync<ArgumentException>(async () =>
        {
            await foreach (var segment in recognizer.TranscribeStreamingAsync(audio, null, ct))
            {
                Assert.Fail($"unexpected segment {segment.Text}");
            }
        });

        var english = await recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { Language = "en" }, ct);
        Assert.Contains(Expected, english.Text, StringComparison.OrdinalIgnoreCase);
        Assert.Equal("en", english.Language);
        foreach (string tag in new[] { "en-US", "EN", "en_GB", "English" })
        {
            var result = await recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { Language = tag }, ct);
            Assert.Equal(english.Text, result.Text);
            Assert.Equal("en", result.Language);
        }

        var german = await recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { Language = "de-DE" }, ct);
        Assert.Equal("de", german.Language);

        var translated = await recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { Translate = true }, ct);
        Assert.Contains(Expected, translated.Text, StringComparison.OrdinalIgnoreCase);
        await Assert.ThrowsAsync<ArgumentException>(() => recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { Language = "xx-XX" }, ct));
    }

    /// <summary>Nemotron detects the language without one; "en-US", "en" and "en_US" select the same prompt and give the same text.</summary>
    [Fact]
    public async Task Nemotron_detects_and_maps_locales()
    {
        var (provider, recognizer) = Load("nemotron-3.5-asr-streaming-0.6b");
        await using var _ = provider;
        var ct = TestContext.Current.CancellationToken;
        Assert.True(recognizer.CanDetectLanguage);
        Assert.False(recognizer.RequiresLanguage);
        Assert.Contains("de-DE", recognizer.SupportedLanguages);
        Assert.DoesNotContain("auto", recognizer.SupportedLanguages);

        var audio = WavFile.Read(SpeechEnvironment.Jfk);
        Assert.Null(SpeechRecognizerWarmUp.Options(recognizer));
        var detected = await recognizer.TranscribeAsync(audio, null, ct);
        Assert.Contains(Expected, detected.Text, StringComparison.OrdinalIgnoreCase);
        var english = await recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { Language = "en" }, ct);
        foreach (string tag in new[] { "en-US", "en_US", "EN" })
        {
            var result = await recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { Language = tag }, ct);
            Assert.Equal(english.Text, result.Text);
        }

        await Assert.ThrowsAsync<ArgumentException>(() => recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { Language = "xx" }, ct));
    }

    /// <summary>An English-only Whisper takes no language: none is fine, a locale is only reported back (normalized).</summary>
    [Fact]
    public async Task English_only_whisper_is_unchanged()
    {
        var (provider, recognizer) = Load("whisper-tiny.en");
        await using var _ = provider;
        var ct = TestContext.Current.CancellationToken;
        Assert.False(recognizer.RequiresLanguage);
        Assert.Empty(recognizer.SupportedLanguages);

        var audio = WavFile.Read(SpeechEnvironment.Jfk);
        var plain = await recognizer.TranscribeAsync(audio, null, ct);
        Assert.Contains(Expected, plain.Text, StringComparison.OrdinalIgnoreCase);
        var tagged = await recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { Language = "en-US" }, ct);
        Assert.Equal(plain.Text, tagged.Text);
        Assert.Equal("en", tagged.Language);
    }

    /// <summary>A multilingual Whisper detects the language and maps "de-DE" to its "de" token.</summary>
    [Fact]
    public async Task Multilingual_whisper_detects_and_maps_locales()
    {
        var (provider, recognizer) = Load("whisper-tiny");
        await using var _ = provider;
        var ct = TestContext.Current.CancellationToken;
        Assert.True(recognizer.CanDetectLanguage);
        Assert.False(recognizer.RequiresLanguage);
        var audio = WavFile.Read(SpeechEnvironment.Jfk);
        var detected = await recognizer.TranscribeAsync(audio, null, ct);
        Assert.Equal("en", detected.Language);
        var english = await recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { Language = "en-GB" }, ct);
        Assert.Equal(detected.Text, english.Text);
        Assert.Equal("en", english.Language);
    }
}
