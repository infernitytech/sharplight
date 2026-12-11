using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Speech;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Core.Tests.Speech;

/// <summary>A spoken-language identifier attached by <see cref="SpeechRecognizerExtensions.WithLanguageIdentifier"/> (#2872).</summary>
public sealed class LanguageIdentifierAttachmentTests
{
    private const int Rate = 16000;

    [Fact]
    public async Task A_request_without_a_language_runs_with_the_identified_one()
    {
        using ISpeechRecognizer inner = new LanguageRecognizer(["en-US", "de-DE", "fr-FR"]);
        var identifier = new FixedIdentifier("de");
        using var recognizer = inner.WithLanguageIdentifier(identifier);
        var audio = new AudioBuffer(new float[Rate], Rate);
        Assert.True(inner.RequiresLanguage);
        Assert.False(recognizer.RequiresLanguage);
        Assert.True(recognizer.CanDetectLanguage);
        Assert.Same(identifier, recognizer.GetService(typeof(ISpokenLanguageIdentifier)));

        var result = await recognizer.TranscribeAsync(audio, cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal("de-DE", result.Language);
        Assert.Equal(["en-US", "de-DE", "fr-FR"], identifier.Candidates);

        result = await recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { Language = "auto" }, TestContext.Current.CancellationToken);
        Assert.Equal("de-DE", result.Language);
        Assert.Equal(2, identifier.Calls);

        await foreach (var segment in recognizer.TranscribeStreamingAsync(audio, cancellationToken: TestContext.Current.CancellationToken))
        {
            Assert.Equal("de-DE", segment.Language);
        }

        Assert.Equal(3, identifier.Calls);
    }

    [Fact]
    public async Task Requests_with_a_language_translations_and_detecting_models_skip_the_identifier()
    {
        var identifier = new FixedIdentifier("de");
        var audio = new AudioBuffer(new float[Rate], Rate);
        using (var recognizer = new LanguageRecognizer(["en-US", "de-DE"]).WithLanguageIdentifier(identifier))
        {
            var result = await recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { Language = "fr" }, TestContext.Current.CancellationToken);
            Assert.Equal("fr", result.Language);
            result = await recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { Translate = true }, TestContext.Current.CancellationToken);
            Assert.Null(result.Language);
        }

        using (var recognizer = new LanguageRecognizer(["en", "de"], detects: true).WithLanguageIdentifier(identifier))
        {
            var result = await recognizer.TranscribeAsync(audio, cancellationToken: TestContext.Current.CancellationToken);
            Assert.Null(result.Language);
        }

        // The identifier knows none of the recognizer's languages: the request goes through unchanged (the recognizer fails it as before).
        using (var recognizer = new LanguageRecognizer(["xx", "yy"]).WithLanguageIdentifier(identifier))
        {
            Assert.True(recognizer.RequiresLanguage);
            var result = await recognizer.TranscribeAsync(audio, cancellationToken: TestContext.Current.CancellationToken);
            Assert.Null(result.Language);
        }

        Assert.Equal(0, identifier.Calls);
    }

    // Reports the request's language on its result and segment.
    private sealed class LanguageRecognizer(IReadOnlyList<string> languages, bool detects = false) : ISpeechRecognizer
    {
        public TaskClientMetadata Metadata { get; } = new(ModelKinds.SpeechRecognition, "languages", "fake");

        public int SampleRate => Rate;

        public IReadOnlyList<string> SupportedLanguages => languages;

        public bool CanDetectLanguage => detects;

        public object? GetService(Type serviceType, object? serviceKey = null) => null;

        public Task<SpeechRecognitionResult> TranscribeAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null, CancellationToken cancellationToken = default)
            => Task.FromResult(new SpeechRecognitionResult("text", options?.Language, [], audio.Duration));

        public async IAsyncEnumerable<TranscriptionSegment> TranscribeStreamingAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            await Task.Yield();
            yield return new TranscriptionSegment { Start = TimeSpan.Zero, End = audio.Duration, Text = "text", Language = options?.Language };
        }

        public void Dispose()
        {
        }
    }

    // Answers the candidate that matches its language.
    private sealed class FixedIdentifier(string language) : ISpokenLanguageIdentifier
    {
        public int Calls { get; private set; }

        public IReadOnlyCollection<string>? Candidates { get; private set; }

        public TaskClientMetadata Metadata { get; } = new(ModelKinds.SpokenLanguageIdentification, "fixed", "fake");

        public int SampleRate => Rate;

        public IReadOnlyList<string> Languages { get; } = ["en", "de", "fr"];

        public TimeSpan MaxDuration => TimeSpan.FromSeconds(30);

        public object? GetService(Type serviceType, object? serviceKey = null) => null;

        public Task<SpokenLanguageIdentification> IdentifyAsync(AudioBuffer audio, SpokenLanguageIdentificationOptions? options = null,
            CancellationToken cancellationToken = default)
        {
            Calls++;
            Candidates = options?.Candidates;
            string label = options?.Candidates?.First(c => SpeechLanguages.Normalize(c) == language) ?? language;
            return Task.FromResult(new SpokenLanguageIdentification([new LabelScore(Languages.ToList().IndexOf(language), label, 1f, 0f)]));
        }

        public void Dispose()
        {
        }
    }
}
