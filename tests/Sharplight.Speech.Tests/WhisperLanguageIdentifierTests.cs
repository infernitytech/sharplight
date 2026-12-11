using Sharplight.Audio;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// A multilingual Whisper recognizer's <see cref="ISpokenLanguageIdentifier"/> (#2877) against transformers (fixtures from
/// <c>tools/make_whisper_language_fixtures.py</c>: the softmax over the language tokens of the decoder step <c>detect_language</c> takes the argmax
/// of) on six clips, the candidate restriction, and that English-only models offer none.
/// </summary>
public sealed class WhisperLanguageIdentifierTests
{
    private static readonly string[] s_clips = ["jfk", "librivox-rotkaeppchen-de", "fleurs-fr-1913-cut", "fleurs-pl-1768-cut", "gigaam-example-ru", "jsut-japanese-14"];

    [Theory]
    [InlineData("whisper-tiny")]
    [InlineData("whisper-base")]
    public async Task The_language_probabilities_match_transformers(string name)
    {
        using var model = Load(name);
        using var recognizer = (ISpeechRecognizer)new EncoderDecoderSpeechRecognizerFactory().Create(model);
        var identifier = Assert.IsAssignableFrom<ISpokenLanguageIdentifier>(recognizer.GetService(typeof(ISpokenLanguageIdentifier)));
        Assert.Same(identifier, recognizer.GetService(typeof(ISpokenLanguageIdentifier)));
        Assert.Equal(recognizer.SupportedLanguages, identifier.Languages);
        Assert.Equal(TimeSpan.FromSeconds(30), identifier.MaxDuration);
        using var fixture = SpeechEnvironment.Fixture($"language.{name}.json");
        foreach (string clip in s_clips)
        {
            var expected = fixture.RootElement.GetProperty(clip);
            var result = await identifier.IdentifyAsync(WavFile.Read(SpeechEnvironment.Audio(clip)), new SpokenLanguageIdentificationOptions { TopK = 0 },
                TestContext.Current.CancellationToken);
            Assert.Equal(identifier.Languages.Count, result.Languages.Count);
            Assert.Equal(expected.GetProperty("language").GetString(), result.Language);
            Assert.Equal(1f, result.Languages.Sum(l => l.Score), 4);
            double worst = result.Languages.Max(l => Math.Abs(l.Score - expected.GetProperty("probabilities").GetProperty(l.Label).GetDouble()));
            TestContext.Current.TestOutputHelper?.WriteLine($"{name} {clip}: {result.Language} {result.Probability:F4}, largest probability difference {worst:E2}");
            Assert.True(worst < 2e-3, $"{clip}: largest probability difference {worst}");
        }

        // Transcription still detects the language after the identifier used the network.
        var transcribed = await recognizer.TranscribeAsync(WavFile.Read(SpeechEnvironment.Audio("librivox-rotkaeppchen-de")),
            new SpeechRecognitionOptions { Timestamps = TimestampGranularity.None }, TestContext.Current.CancellationToken);
        Assert.Equal("de", transcribed.Language);
    }

    [Fact]
    public async Task Candidates_restrict_and_renormalize_the_answer_in_their_own_spelling()
    {
        using var model = Load("whisper-tiny");
        using var recognizer = (ISpeechRecognizer)new EncoderDecoderSpeechRecognizerFactory().Create(model);
        var identifier = (ISpokenLanguageIdentifier)recognizer.GetService(typeof(ISpokenLanguageIdentifier))!;
        using var fixture = SpeechEnvironment.Fixture("language.whisper-tiny.json");
        var probabilities = fixture.RootElement.GetProperty("gigaam-example-ru").GetProperty("probabilities");
        var audio = WavFile.Read(SpeechEnvironment.Audio("gigaam-example-ru"));
        var result = await identifier.IdentifyAsync(audio, new SpokenLanguageIdentificationOptions { Candidates = ["en-US", "German", "ru-RU", "uk", "xx"], TopK = 0 },
            TestContext.Current.CancellationToken);

        Assert.Equal("ru-RU", result.Language);
        Assert.Equal(["en-US", "German", "ru-RU", "uk"], result.Languages.Select(l => l.Label).Order());
        Assert.Equal(1f, result.Languages.Sum(l => l.Score), 4);
        double total = new[] { "en", "de", "ru", "uk" }.Sum(c => probabilities.GetProperty(c).GetDouble());
        Assert.Equal(probabilities.GetProperty("ru").GetDouble() / total, result.Probability, 0.002);

        await Assert.ThrowsAsync<ArgumentException>(() => identifier.IdentifyAsync(audio, new SpokenLanguageIdentificationOptions { Candidates = ["xx"] },
            TestContext.Current.CancellationToken));
    }

    [Fact]
    public void English_only_models_offer_no_identifier()
    {
        using var model = Load("whisper-tiny.en");
        using var recognizer = (ISpeechRecognizer)new EncoderDecoderSpeechRecognizerFactory().Create(model);
        Assert.False(recognizer.CanDetectLanguage);
        Assert.Null(recognizer.GetService(typeof(ISpokenLanguageIdentifier)));
    }

    private static TaskModel Load(string name)
    {
        string path = SpeechEnvironment.HuggingFace(name);
        if (!SpeechEnvironment.Available(path, "cpu") || !s_clips.All(c => File.Exists(SpeechEnvironment.Audio(c))))
        {
            Assert.Skip($"{path} or a clip of ~/models/audio is missing.");
        }

        return TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = SpeechEnvironment.Device("cpu")! }] });
    }
}
