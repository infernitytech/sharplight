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

    [Fact]
    public async Task A_live_transcription_without_a_language_starts_after_the_identification_window_and_replays_the_held_audio()
    {
        using ISpeechRecognizer inner = new LanguageRecognizer(["en-US", "de-DE", "fr-FR"]);
        var identifier = new FixedIdentifier("de");
        using var recognizer = inner.WithLanguageIdentifier(identifier);

        // 2 s of silence, then 1.5 s of tone, in 100 ms pieces: the identifier hears 250 ms before the onset and the 1 s window after it.
        var updates = await CollectAsync(recognizer.TranscribeLiveAsync(Pieces(Silence(2.0), Tone(1.5)), cancellationToken: TestContext.Current.CancellationToken));
        var update = Assert.Single(updates);
        Assert.Equal("de-DE", update.Language);
        Assert.Equal(TimeSpan.FromSeconds(3.5), update.End);
        Assert.Equal(1, identifier.Calls);
        Assert.InRange(identifier.Heard.TotalSeconds, 1.25, 1.36);

        // A named language skips the identifier.
        updates = await CollectAsync(recognizer.TranscribeLiveAsync(Pieces(Tone(1.5)), new SpeechRecognitionOptions { Language = "fr" },
            TestContext.Current.CancellationToken));
        Assert.Equal("fr", Assert.Single(updates).Language);
        Assert.Equal(1, identifier.Calls);
    }

    [Fact]
    public async Task A_live_transcription_shorter_than_the_window_is_identified_at_its_end()
    {
        var identifier = new FixedIdentifier("fr");
        using var recognizer = new LanguageRecognizer(["en", "fr"]).WithLanguageIdentifier(identifier);
        var options = new SpeechRecognitionOptions { Live = new LiveTranscriptionOptions { LanguageIdentificationWindow = TimeSpan.FromSeconds(2) } };
        var update = Assert.Single(await CollectAsync(recognizer.TranscribeLiveAsync(Pieces(Tone(0.5)), options, TestContext.Current.CancellationToken)));
        Assert.Equal("fr", update.Language);
        Assert.Equal(TimeSpan.FromSeconds(0.5), update.End);
        Assert.InRange(identifier.Heard.TotalSeconds, 0.49, 0.51);

        // No audio at all: nothing to transcribe, no identification.
        Assert.Empty(await CollectAsync(recognizer.TranscribeLiveAsync(Pieces(), options, TestContext.Current.CancellationToken)));
        Assert.Equal(1, identifier.Calls);
    }

    [Fact]
    public async Task Long_leading_silence_is_dropped_and_the_update_times_still_count_from_the_stream_start()
    {
        var inner = new LanguageRecognizer(["en", "de"]);
        using var recognizer = inner.WithLanguageIdentifier(new FixedIdentifier("en"));
        var update = Assert.Single(await CollectAsync(recognizer.TranscribeLiveAsync(Pieces(Silence(30), Tone(1.5)), cancellationToken: TestContext.Current.CancellationToken)));
        Assert.Equal(TimeSpan.FromSeconds(31.5), update.End);
        Assert.Equal(TimeSpan.FromSeconds(31.5), update.Received);
        Assert.Equal(TimeSpan.FromSeconds(31.5), Assert.Single(update.Words).End);

        // The inner transcription got at most the held-back leading audio before the speech.
        Assert.InRange(inner.LiveReceived.TotalSeconds, 1.5, 1.5 + LiveLanguageIdentification.MaxLeadingAudio.TotalSeconds);
    }

    private static float[] Silence(double seconds) => new float[(int)(seconds * Rate)];

    private static float[] Tone(double seconds)
        => Enumerable.Range(0, (int)(seconds * Rate)).Select(i => 0.1f * MathF.Sin(2 * MathF.PI * 220 * i / Rate)).ToArray();

    // The parts in 100 ms pieces.
    private static async IAsyncEnumerable<AudioBuffer> Pieces(params float[][] parts)
    {
        foreach (float[] samples in parts.SelectMany(p => p).Chunk(Rate / 10))
        {
            await Task.Yield();
            yield return new AudioBuffer(samples, Rate);
        }
    }

    private static async Task<List<SpeechRecognitionUpdate>> CollectAsync(IAsyncEnumerable<SpeechRecognitionUpdate> updates)
    {
        var list = new List<SpeechRecognitionUpdate>();
        await foreach (var update in updates)
        {
            list.Add(update);
        }

        return list;
    }

    // Reports the request's language on its result and segment.
    private sealed class LanguageRecognizer(IReadOnlyList<string> languages, bool detects = false) : ISpeechRecognizer
    {
        public TimeSpan LiveReceived { get; private set; }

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

        // One final update over everything received, when the audio ends.
        public async IAsyncEnumerable<SpeechRecognitionUpdate> TranscribeLiveAsync(IAsyncEnumerable<AudioBuffer> audio, SpeechRecognitionOptions? options = null,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            Assert.NotNull(options?.Language);
            long frames = 0;
            await foreach (var piece in audio.WithCancellation(cancellationToken))
            {
                frames += piece.FrameCount;
            }

            LiveReceived = TimeSpan.FromSeconds((double)frames / Rate);
            yield return new SpeechRecognitionUpdate
            {
                Kind = SpeechRecognitionUpdateKind.Final,
                Text = "text",
                End = LiveReceived,
                Received = LiveReceived,
                Words = [new WordTiming("text", TimeSpan.Zero, LiveReceived)],
                Language = options.Language,
            };
        }

        public void Dispose()
        {
        }
    }

    // Answers the candidate that matches its language.
    private sealed class FixedIdentifier(string language) : ISpokenLanguageIdentifier
    {
        public int Calls { get; private set; }

        public TimeSpan Heard { get; private set; }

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
            Heard = audio.Duration;
            Candidates = options?.Candidates;
            string label = options?.Candidates?.First(c => SpeechLanguages.Normalize(c) == language) ?? language;
            return Task.FromResult(new SpokenLanguageIdentification([new LabelScore(Languages.ToList().IndexOf(language), label, 1f, 0f)]));
        }

        public void Dispose()
        {
        }
    }
}
