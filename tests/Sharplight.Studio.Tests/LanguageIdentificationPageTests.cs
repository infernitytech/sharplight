using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Speech;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels.Audio;
using Sharplight.Studio.ViewModels.Inference;
using Sharplight.Studio.ViewModels.Inference.Parameters;
using Sharplight.Studio.ViewModels.Speech;

namespace Sharplight.Studio.Tests;

/// <summary>Spoken-language identifiers in Studio (#2880): a runnable kind, the Transcribe page's Automatic language and the Audio page's Identify language mode.</summary>
public sealed class LanguageIdentificationPageTests
{
    private static string WriteWav(TestServices services, string name, double seconds = 3)
    {
        string path = services.Directory + "/" + name;
        int rate = 16000;
        TestWav.Write(path, new AudioBuffer(Enumerable.Range(0, (int)(rate * seconds)).Select(i => 0.2f * MathF.Sin(2 * MathF.PI * 220 * i / rate)).ToArray(), rate));
        return path;
    }

    // A Canary-like recognizer: several languages, no detection of its own.
    private static FakeRecognizer Canary(TestServices services)
    {
        var client = new FakeRecognizer { SupportedLanguages = ["en", "de", "fr", "es"] };
        var model = new FakeModel("canary-1b-v2") { Kind = ModelKinds.SpeechRecognition };
        model.Clients[typeof(ISpeechRecognizer)] = client;
        services.Runtime.Add(model);
        return client;
    }

    private static FakeLanguageIdentifier Identifier(TestServices services, string id = "voxlingua107-ecapa")
    {
        var client = new FakeLanguageIdentifier();
        var model = new FakeModel(id) { Kind = ModelKinds.SpokenLanguageIdentification };
        model.Clients[typeof(ISpokenLanguageIdentifier)] = client;
        services.Runtime.Add(model);
        return client;
    }

    private static ChoiceParameterViewModel Choice(ParameterPanelViewModel panel, string key) => panel.Parameters.OfType<ChoiceParameterViewModel>().Single(parameter => parameter.Key == key);

    private static async Task WaitFor(Func<bool> condition)
    {
        for (int i = 0; i < 400 && !condition(); i++)
        {
            await Task.Delay(10, TestContext.Current.CancellationToken);
        }

        Assert.True(condition());
    }

    [Fact]
    public void Kind_IsRunnable_AndOpensTheAudioPage()
    {
        var info = ModelKindCatalog.For(ModelKinds.SpokenLanguageIdentification);
        Assert.True(info.Runnable);
        Assert.Equal("Language identification", info.Title);
        var model = new FakeModel("voxlingua107-ecapa") { Kind = ModelKinds.SpokenLanguageIdentification };
        Assert.Equal("Audio", new Sharplight.Studio.ViewModels.Models.LoadedModelViewModel(model).OpenText);
    }

    [Fact]
    public async Task Transcribe_ModelThatNeedsALanguage_OffersAutomatic_WithAnIdentifier_AndRunsInTheIdentifiedLanguage()
    {
        using var services = new TestServices();
        var recognizer = Canary(services);
        var page = new TranscribePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        var language = Choice(page.Panel, "language");
        await WaitFor(() => page.RequiresLanguage);

        // Without an identifier: no Automatic, a language is preselected.
        Assert.DoesNotContain(language.Choices, choice => choice.Value == TranscribePageViewModel.AutomaticLanguage);
        Assert.False(page.ShowsLanguageIdentifier);

        // With one: Automatic comes first and is the default; the identifier picker shows.
        var identifier = Identifier(services);
        await WaitFor(() => page.LanguageIdentifiers.HasModels);
        Assert.Equal(TranscribePageViewModel.AutomaticLanguage, language.Choices[0].Value);
        Assert.Equal("Automatic", language.Choices[0].Label);
        Assert.Equal(TranscribePageViewModel.AutomaticLanguage, language.Value);
        Assert.True(page.IsAutomaticLanguage);
        Assert.True(page.ShowsLanguageIdentifier);
        Assert.Equal("voxlingua107-ecapa", page.LanguageIdentifiers.SelectedModel!.Id);
        Assert.Contains("language identifier", language.Hint, StringComparison.Ordinal);
        Assert.Null(page.Panel.Options.Language);

        Assert.True(await page.SetAudioAsync(WriteWav(services, "rede.wav")));
        page.RunCommand.Execute(null);
        await page.Queue.Items.Single().Completion.WaitAsync(TestContext.Current.CancellationToken);

        // The identifier chose among the recognizer's languages; the recognizer ran in German and the page says the language was identified.
        var asked = Assert.Single(identifier.Requests)!;
        Assert.Equal(["en", "de", "fr", "es"], asked.Candidates!);
        Assert.Equal("de", Assert.Single(recognizer.Requests)!.Language);
        Assert.Equal("de (identified)", page.ResultLanguage);
        var output = Assert.Single(page.Gallery.Items);
        Assert.Contains("language: de (identified)", output.Facts);

        // A history entry restores the identified language.
        var reopened = new TranscribePageViewModel(services.Services, new FakeNavigator());
        reopened.History.RestoreCommand.Execute(reopened.History.Items[0]);
        Assert.Equal("de (identified)", reopened.ResultLanguage);

        // A language the user names goes to the recognizer as it is, without the identifier.
        language.Deserialize("fr");
        Assert.False(page.ShowsLanguageIdentifier);
        page.RunCommand.Execute(null);
        await page.Queue.Items.Last().Completion.WaitAsync(TestContext.Current.CancellationToken);
        Assert.Single(identifier.Requests);
        Assert.Equal("fr", recognizer.Requests[^1]!.Language);
        Assert.Equal("fr", page.ResultLanguage);

        // When the identifier goes away, Automatic goes with it.
        await services.Runtime.UnloadAsync("voxlingua107-ecapa");
        await WaitFor(() => !page.LanguageIdentifiers.HasModels);
        Assert.DoesNotContain(language.Choices, choice => choice.Value == TranscribePageViewModel.AutomaticLanguage);
    }

    [Fact]
    public async Task Transcribe_ModelThatDetectsTheLanguage_KeepsDetectTheLanguage_AndDoesNotUseTheIdentifier()
    {
        using var services = new TestServices();
        var recognizer = Canary(services);
        recognizer.CanDetectLanguage = true;
        var identifier = Identifier(services);
        var page = new TranscribePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        await page.RefreshLanguagesAsync(page.SelectedModel);
        var language = Choice(page.Panel, "language");

        Assert.Equal("", language.Choices[0].Value);
        Assert.DoesNotContain(language.Choices, choice => choice.Value == TranscribePageViewModel.AutomaticLanguage);
        Assert.True(await page.SetAudioAsync(WriteWav(services, "talk.wav")));
        page.RunCommand.Execute(null);
        await page.Queue.Items.Single().Completion.WaitAsync(TestContext.Current.CancellationToken);
        Assert.Empty(identifier.Requests);
        Assert.Equal("en", page.ResultLanguage);
    }

    [Fact]
    public async Task TranscribeLive_Automatic_IdentifiesTheLanguageFromTheFirstSpeech_AndShowsIt()
    {
        using var services = new TestServices();
        var recognizer = Canary(services);
        var identifier = Identifier(services);
        var page = new TranscribePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        await WaitFor(() => page.RequiresLanguage && page.IsAutomaticLanguage);
        page.IsLiveMode = true;
        page.Panel.Parameters.OfType<NumberParameterViewModel>().Single(parameter => parameter.Key == "interval").Value = 0.5;

        page.RunCommand.Execute(null);
        var item = page.Queue.Items.Single();
        await WaitFor(() => services.Audio.LastStream is not null && page.IsListening);
        Assert.Contains("language is identified", page.LiveStatus, StringComparison.Ordinal);
        var microphone = services.Audio.LastStream!;
        microphone.Speak(4);
        await WaitFor(() => page.LiveConfirmedText.Length > 0 || page.LivePartialText.Length > 0);
        Assert.Equal("de (identified)", page.ResultLanguage);

        page.StopListeningCommand.Execute(null);
        await item.Completion.WaitAsync(TestContext.Current.CancellationToken);
        Assert.Equal(RunStatus.Completed, item.Status);
        await WaitFor(() => !page.IsLive);
        Assert.Single(identifier.Requests);
        Assert.All(recognizer.Requests, options => Assert.Equal("de", options!.Language));
        Assert.Equal("de (identified)", page.ResultLanguage);
        Assert.Contains("language: de (identified)", page.ResultSummary, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Audio_IdentifyLanguage_ListsTheTopFiveLanguages_WithTheirProbabilities()
    {
        using var services = new TestServices();
        var identifier = Identifier(services);
        var page = new AudioPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();

        Assert.Equal(AudioMode.LanguageIdentification, page.Mode);
        Assert.True(page.IsLanguageIdentification);
        Assert.True(page.ShowsScores);
        Assert.False(page.IsTagging);
        Assert.Equal("Identify language", page.RunText);
        Assert.False(page.RunCommand.CanExecute(null));
        Assert.True(await page.SetAudioAsync(WriteWav(services, "rede.wav")));
        Assert.True(page.RunCommand.CanExecute(null));

        page.RunCommand.Execute(null);
        await page.Queue.Items.Single().Completion.WaitAsync(TestContext.Current.CancellationToken);
        await WaitFor(() => page.HasResult);

        Assert.Equal(AudioPageViewModel.IdentifiedLanguages, Assert.Single(identifier.Requests)!.TopK);
        Assert.Equal(["German (de)", "English (en)", "Dutch (nl)", "French (fr)", "Swedish (sv)"], page.Tags.Select(tag => tag.Label));
        Assert.Equal(0.7, page.Tags[0].Score, 3);
        Assert.Contains("language: German (de)", page.ResultSummary, StringComparison.Ordinal);

        // The history restores the list.
        var reopened = new AudioPageViewModel(services.Services, new FakeNavigator());
        await reopened.ActivateAsync();
        reopened.History.RestoreCommand.Execute(reopened.History.Items[0]);
        Assert.Equal(5, reopened.Tags.Count);
    }

    [Fact]
    public void LanguageLabel_NamesKnownCodes_AndKeepsUnknownOnes()
    {
        Assert.Equal("German (de)", AudioPageViewModel.LanguageLabel("de"));
        Assert.Equal("xx", AudioPageViewModel.LanguageLabel("xx"));
    }

    [Fact]
    public void Inspector_RecognizesASpeechBrainLanguageIdentifierFolder()
    {
        string folder = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "audio-models", "lang-id-voxlingua107-ecapa");
        Assert.SkipUnless(File.Exists(Path.Combine(folder, "embedding_model.ckpt")), "~/models/audio-models/lang-id-voxlingua107-ecapa is not there (artifact models/lang-id-voxlingua107-ecapa.tar.gz).");
        Assert.Equal(ModelKinds.SpokenLanguageIdentification, ModelInspector.Inspect(folder).Kind);
    }
}
