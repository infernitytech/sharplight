using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Speech;
using Sharplight.Studio.Models;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels;
using Sharplight.Studio.ViewModels.Inference;
using Sharplight.Studio.ViewModels.Inference.Parameters;
using Sharplight.Studio.ViewModels.Speech;

namespace Sharplight.Studio.Tests;

/// <summary>The Transcribe and Speak pages over fake task clients.</summary>
public sealed class SpeechPageTests
{
    private static string WriteWav(TestServices services, string name, double seconds = 3)
    {
        string path = services.Directory + "/" + name;
        int rate = 16000;
        TestWav.Write(path, new AudioBuffer(Enumerable.Range(0, (int)(rate * seconds)).Select(i => 0.2f * MathF.Sin(2 * MathF.PI * 220 * i / rate)).ToArray(), rate));
        return path;
    }

    private static FakeModel Recognizer(TestServices services, out FakeRecognizer client)
    {
        client = new FakeRecognizer();
        var model = new FakeModel("whisper-tiny") { Kind = ModelKinds.SpeechRecognition };
        model.Clients[typeof(ISpeechRecognizer)] = client;
        services.Runtime.Add(model);
        return model;
    }

    private static FakeModel Synthesizer(TestServices services, out FakeSynthesizer client)
    {
        client = new FakeSynthesizer();
        var model = new FakeModel("outetts") { Kind = ModelKinds.SpeechSynthesis };
        model.Clients[typeof(ISpeechSynthesizer)] = client;
        services.Runtime.Add(model);
        return model;
    }

    private static void AddModel(TestServices services, string name, FakeSynthesizer client)
    {
        var model = new FakeModel(name) { Kind = ModelKinds.SpeechSynthesis };
        model.Clients[typeof(ISpeechSynthesizer)] = client;
        services.Runtime.Add(model);
    }

    private static async Task WaitFor(Func<bool> condition)
    {
        for (int i = 0; i < 400 && !condition(); i++)
        {
            await Task.Delay(10, TestContext.Current.CancellationToken);
        }

        Assert.True(condition());
    }

    [Fact]
    public async Task Transcribe_StreamsSegments_AndKeepsTheRunInHistoryAndGallery()
    {
        using var services = new TestServices();
        Recognizer(services, out var client);
        var page = new TranscribePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        Assert.True(page.HasModel);
        Assert.False(page.RunCommand.CanExecute(null));
        Assert.Contains("Choose or record audio", page.RunHint, StringComparison.Ordinal);

        Assert.True(await page.SetAudioAsync(WriteWav(services, "talk.wav")));
        Assert.Contains("3.0 s", page.AudioSummary, StringComparison.Ordinal);
        Assert.True(page.RunCommand.CanExecute(null));

        page.Panel.Parameters.OfType<Sharplight.Studio.ViewModels.Inference.Parameters.NumberParameterViewModel>().Single(parameter => parameter.Key == "beam").Value = 5;
        page.Panel.Parameters.OfType<Sharplight.Studio.ViewModels.Inference.Parameters.ChoiceParameterViewModel>().First(parameter => parameter.Key == "task").Deserialize("translate");
        page.RunCommand.Execute(null);
        await page.Queue.Items.Single().Completion.WaitAsync(TestContext.Current.CancellationToken);

        Assert.Equal(RunStatus.Completed, page.Queue.Items[0].Status);
        Assert.Equal(2, page.Segments.Count);
        Assert.Equal("00:00.0 - 00:02.5", page.Segments[0].Time);
        Assert.Equal("And so, my fellow Americans, ask not what your country can do for you.", page.TranscriptText);
        Assert.Equal("en", page.ResultLanguage);
        Assert.True(page.HasResult);
        var options = Assert.Single(client.Requests)!;
        Assert.Equal(5, options.BeamSize);
        Assert.True(options.Translate);
        Assert.Null(options.Language);

        var run = Assert.Single(page.History.Items);
        Assert.Equal("talk.wav", run.Title);
        Assert.Equal("whisper-tiny", run.Record.Model);
        var output = Assert.Single(page.Gallery.Items);
        Assert.Equal(["transcript.txt", "transcript.srt", "transcript.vtt", "transcript.json"], output.Files.Select(file => file.Name));
        Assert.Contains("language: en", output.Facts);
        string srt = await File.ReadAllTextAsync(output.Files[1].Path, TestContext.Current.CancellationToken);
        Assert.StartsWith("1\n00:00:00,000 --> 00:00:02,500\nAnd so, my fellow Americans,\n\n2\n", srt, StringComparison.Ordinal);
        string vtt = await File.ReadAllTextAsync(output.Files[2].Path, TestContext.Current.CancellationToken);
        Assert.StartsWith("WEBVTT\n\n00:00:00.000 --> 00:00:02.500\n", vtt, StringComparison.Ordinal);

        // The parameters of the last run come back when the page is opened again, and a history entry restores its result and options.
        var reopened = new TranscribePageViewModel(services.Services, new FakeNavigator());
        Assert.Equal(5, reopened.Panel.Options.BeamSize);
        reopened.Panel.ResetToDefaultsCommand.Execute(null);
        reopened.History.RestoreCommand.Execute(reopened.History.Items[0]);
        Assert.Equal(2, reopened.Segments.Count);
        Assert.Equal(5, reopened.Panel.Options.BeamSize);
        Assert.Equal("talk.wav", reopened.AudioPath);
    }

    [Fact]
    public async Task Transcribe_ModelThatCannotDetectTheLanguage_PreselectsOne_UnlessItTranslates()
    {
        using var services = new TestServices();
        Recognizer(services, out var client);
        // Canary-like: several languages (region tags and duplicates as an HF import lists them), no detection.
        client.SupportedLanguages = ["en", "de-DE", "de", "fr", "es"];
        var page = new TranscribePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        var language = page.Panel.Parameters.OfType<Sharplight.Studio.ViewModels.Inference.Parameters.ChoiceParameterViewModel>().Single(parameter => parameter.Key == "language");
        var task = page.Panel.Parameters.OfType<Sharplight.Studio.ViewModels.Inference.Parameters.ChoiceParameterViewModel>().Single(parameter => parameter.Key == "task");
        await WaitFor(() => page.RequiresLanguage);

        // The list is the model's languages (normalized, distinct, by name) without "Detect the language", and one is preselected.
        Assert.Equal(["English", "French", "German", "Spanish"], language.Choices.Select(choice => choice.Label));
        Assert.DoesNotContain(language.Choices, choice => choice.Value.Length == 0);
        Assert.Equal(TranscribePageViewModel.PreferredLanguage(["de", "en", "es", "fr"]), language.Value);
        Assert.Contains("cannot detect the language", language.Hint, StringComparison.Ordinal);

        // A request names the language, so the recognizer does not fail.
        Assert.True(await page.SetAudioAsync(WriteWav(services, "talk.wav")));
        language.Deserialize("de");
        page.RunCommand.Execute(null);
        await page.Queue.Items.Single().Completion.WaitAsync(TestContext.Current.CancellationToken);
        Assert.Equal("de", Assert.Single(client.Requests)!.Language);

        // Translating to English works without a language: detection is offered again; the user's choice stays.
        task.Deserialize("translate");
        Assert.Equal("", language.Choices[0].Value);
        Assert.Equal("de", language.Value);
        Assert.Contains("Detected from the audio", language.Hint, StringComparison.Ordinal);
        language.Deserialize("");
        task.Deserialize("transcribe");
        Assert.NotEqual("", language.Value);

        // A model that detects the language keeps "Detect the language" as the default.
        client.CanDetectLanguage = true;
        await page.RefreshLanguagesAsync(page.SelectedModel);
        Assert.False(page.RequiresLanguage);
        Assert.Equal("", language.Choices[0].Value);
        Assert.Equal("", language.Value);
        Assert.Equal(5, language.Choices.Count);
    }

    [Fact]
    public void PreferredLanguage_IsTheUiLanguage_ElseEnglish_ElseTheFirst()
    {
        var culture = System.Globalization.CultureInfo.CurrentUICulture;
        try
        {
            System.Globalization.CultureInfo.CurrentUICulture = new System.Globalization.CultureInfo("de-AT");
            Assert.Equal("de", TranscribePageViewModel.PreferredLanguage(["en", "de", "fr"]));
            Assert.Equal("en", TranscribePageViewModel.PreferredLanguage(["fr", "en"]));
            Assert.Equal("fr", TranscribePageViewModel.PreferredLanguage(["fr", "es"]));
        }
        finally
        {
            System.Globalization.CultureInfo.CurrentUICulture = culture;
        }
    }

    [Fact]
    public async Task Transcribe_ExportsTextSrtAndVtt_AndCopies()
    {
        using var services = new TestServices();
        Recognizer(services, out _);
        var page = new TranscribePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        await page.SetAudioAsync(WriteWav(services, "speech.wav"));
        page.RunCommand.Execute(null);
        await page.Queue.Items.Single().Completion.WaitAsync(TestContext.Current.CancellationToken);

        string target = services.Directory + "/out.srt";
        services.Platform.SaveTo = target;
        await page.ExportCommand.ExecuteAsync("srt");
        Assert.Contains("00:00:02,500 --> 00:00:06,000", await File.ReadAllTextAsync(target, TestContext.Current.CancellationToken), StringComparison.Ordinal);
        await page.ExportCommand.ExecuteAsync("txt");
        Assert.Equal("And so, my fellow Americans, ask not what your country can do for you.\n", await File.ReadAllTextAsync(target, TestContext.Current.CancellationToken));

        await page.CopyCommand.ExecuteAsync(null);
        Assert.Equal("And so, my fellow Americans, ask not what your country can do for you.", services.Platform.Copied.Single());
    }

    [Fact]
    public async Task Transcribe_Cancel_StopsTheRun_AndAFailureIsShown()
    {
        using var services = new TestServices();
        Recognizer(services, out var client);
        client.Gate = new TaskCompletionSource();
        var page = new TranscribePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        await page.SetAudioAsync(WriteWav(services, "long.wav"));
        page.RunCommand.Execute(null);
        var item = page.Queue.Items.Single();
        await WaitFor(() => page.Segments.Count == 1);
        Assert.True(page.IsTranscribing);

        page.CancelCommand.Execute(null);
        await item.Completion.WaitAsync(TestContext.Current.CancellationToken);
        Assert.Equal(RunStatus.Cancelled, item.Status);
        Assert.False(page.IsTranscribing);
        Assert.Empty(page.History.Items);   // a cancelled run is not kept

        client.Gate = null;
        client.Failure = new InvalidOperationException("decoder exploded");
        page.RunCommand.Execute(null);
        var failed = page.Queue.Items[1];
        await failed.Completion.WaitAsync(TestContext.Current.CancellationToken);
        Assert.Equal(RunStatus.Failed, failed.Status);
        Assert.Equal("decoder exploded", page.Notice);
        var run = Assert.Single(page.History.Items);
        Assert.True(run.IsFailed);
        Assert.Empty(page.Gallery.Items);
    }

    [Fact]
    public async Task Transcribe_RefusesUnreadableFiles_AndMissingFiles()
    {
        using var services = new TestServices();
        Recognizer(services, out _);
        var page = new TranscribePageViewModel(services.Services, new FakeNavigator());
        string mp3 = services.Directory + "/song.mp3";
        await File.WriteAllBytesAsync(mp3, [1, 2, 3], TestContext.Current.CancellationToken);

        Assert.False(await page.SetAudioAsync(mp3));
        Assert.Contains("cannot be read", page.Notice, StringComparison.Ordinal);
        Assert.False(await page.SetAudioAsync(services.Directory + "/missing.wav"));
        Assert.Contains("does not exist", page.Notice, StringComparison.Ordinal);
        string broken = services.Directory + "/broken.wav";
        await File.WriteAllBytesAsync(broken, new byte[64], TestContext.Current.CancellationToken);
        Assert.False(await page.SetAudioAsync(broken));
        Assert.Contains("cannot be read", page.Notice, StringComparison.Ordinal);
        Assert.False(page.HasAudio);
    }

    [Fact]
    public async Task Transcribe_RecordsTheMicrophone_WhenARecorderExists()
    {
        using var services = new TestServices();
        Recognizer(services, out _);
        services.Audio.OnRecorded = path => TestWav.Write(path, new AudioBuffer(new float[16000], 16000));
        var page = new TranscribePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        Assert.True(page.CanRecord);

        await page.ToggleRecordingCommand.ExecuteAsync(null);
        Assert.True(page.IsRecording);
        Assert.False(page.RunCommand.CanExecute(null));
        await page.ToggleRecordingCommand.ExecuteAsync(null);
        Assert.False(page.IsRecording);
        Assert.True(page.HasAudio);
        Assert.True(page.RunCommand.CanExecute(null));

        services.Audio.IsAvailable = false;
        var noMic = new TranscribePageViewModel(services.Services, new FakeNavigator());
        Assert.False(noMic.CanRecord);
        await noMic.ToggleRecordingCommand.ExecuteAsync(null);
        Assert.Contains("No audio device", noMic.Notice, StringComparison.Ordinal);
    }

    [Fact]
    public async Task TranscribeLive_ReDecodesTheMicrophone_AndStopConfirmsTheRest()
    {
        using var services = new TestServices();
        Recognizer(services, out var client);
        var page = new TranscribePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        Assert.False(page.IsLiveMode);
        page.IsLiveMode = true;
        Assert.True(page.IsLiveMode);
        Assert.False(page.IsFileMode);
        Assert.Equal("Start listening", page.RunText);
        Assert.Equal("", page.RunHint);
        Assert.True(page.RunCommand.CanExecute(null));
        page.Panel.Parameters.OfType<Sharplight.Studio.ViewModels.Inference.Parameters.NumberParameterViewModel>().Single(parameter => parameter.Key == "interval").Value = 0.5;

        page.RunCommand.Execute(null);
        var item = page.Queue.Items.Single();
        Assert.True(page.IsLive);
        Assert.False(page.RunCommand.CanExecute(null));
        await WaitFor(() => services.Audio.LastStream is not null && page.IsListening);
        var microphone = services.Audio.LastStream!;
        Assert.Equal(16000, microphone.SampleRate);
        Assert.StartsWith("Listening", page.LiveStatus, StringComparison.Ordinal);

        // The default re-decoding: the first pass is unconfirmed (partial), the second agrees with it and confirms the words that end well before the
        // audio does (the fake's first segment ends at 2.5 s).
        microphone.Speak(0.5);
        await WaitFor(() => page.LivePartialText.Length > 0);
        Assert.Equal("", page.LiveConfirmedText);
        Assert.Contains("latency", page.LiveStatus, StringComparison.Ordinal);
        microphone.Speak(4);
        await WaitFor(() => page.LiveConfirmedText.Length > 0);
        Assert.StartsWith("And so, my fellow Americans,", page.LiveConfirmedText, StringComparison.Ordinal);
        Assert.True(page.IsLive);
        Assert.False(page.ShowsSegments);

        page.StopListeningCommand.Execute(null);
        Assert.True(microphone.IsStopped);
        Assert.False(page.IsListening);
        await item.Completion.WaitAsync(TestContext.Current.CancellationToken);
        Assert.Equal(RunStatus.Completed, item.Status);
        await WaitFor(() => !page.IsLive);
        Assert.Equal("", page.LivePartialText);
        Assert.True(page.ShowsSegments);
        Assert.False(page.ShowsPlaceholder);
        Assert.Equal("And so, my fellow Americans, ask not what your country can do for you.", page.TranscriptText);
        Assert.Contains("mode: live", page.ResultSummary, StringComparison.Ordinal);
        Assert.Contains("latency: ", page.ResultSummary, StringComparison.Ordinal);
        Assert.All(client.Requests, options => Assert.Equal(TimeSpan.FromSeconds(0.5), options!.Live!.UpdateInterval));

        Assert.Equal("Live transcription", Assert.Single(page.History.Items).Title);
        var output = Assert.Single(page.Gallery.Items);
        Assert.Equal(["transcript.txt", "transcript.srt", "transcript.vtt", "transcript.json"], output.Files.Select(file => file.Name));
        Assert.Equal("And so, my fellow Americans, ask not what your country can do for you.\n", await File.ReadAllTextAsync(output.Files[0].Path, TestContext.Current.CancellationToken));
        Assert.True(page.RunCommand.CanExecute(null));
    }

    [Fact]
    public async Task TranscribeLive_ShowsTheConfirmedTextAndThePartialTail_OfAStreamingModel()
    {
        using var services = new TestServices();
        var client = new StreamingRecognizer();
        var model = new FakeModel("stt-1b") { Kind = ModelKinds.SpeechRecognition };
        model.Clients[typeof(ISpeechRecognizer)] = client;
        services.Runtime.Add(model);
        var page = new TranscribePageViewModel(services.Services, new FakeNavigator()) { IsLiveMode = true };
        await page.ActivateAsync();
        page.RunCommand.Execute(null);
        var item = page.Queue.Items.Single();
        await WaitFor(() => services.Audio.LastStream is not null && page.IsListening);
        var microphone = services.Audio.LastStream!;
        Assert.Equal(24000, microphone.SampleRate);

        microphone.Speak(1);
        await WaitFor(() => page.LivePartialText == "Hello");
        Assert.Equal("", page.LiveConfirmedText);
        Assert.Equal("Listening · 1.0 s heard · latency 0.4 s", page.LiveStatus);

        microphone.Speak(1);
        await WaitFor(() => page.LiveConfirmedText == "Hello world." && page.LivePartialText == " How");
        Assert.Equal("Listening · 2.0 s heard · latency 0.3 s", page.LiveStatus);

        page.StopListeningCommand.Execute(null);
        await item.Completion.WaitAsync(TestContext.Current.CancellationToken);
        await WaitFor(() => !page.IsLive);
        Assert.Equal("Hello world. How are you?", page.TranscriptText);
        Assert.Equal(2, page.Segments.Count);
        Assert.Equal("en", page.ResultLanguage);

        // Cancelling a live run closes the microphone and keeps nothing.
        page.RunCommand.Execute(null);
        var second = page.Queue.Items.Single(run => run != item);
        await WaitFor(() => services.Audio.LastStream != microphone && page.IsListening);
        page.CancelCommand.Execute(null);
        Assert.True(services.Audio.LastStream!.IsStopped);
        await second.Completion.WaitAsync(TestContext.Current.CancellationToken);
        Assert.Equal(RunStatus.Cancelled, second.Status);
        await WaitFor(() => !page.IsLive);
        Assert.Single(page.History.Items);
    }

    [Fact]
    public async Task TranscribeLive_NeedsAMicrophone()
    {
        using var services = new TestServices();
        Recognizer(services, out _);
        services.Audio.IsAvailable = false;
        var page = new TranscribePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        page.IsLiveMode = true;
        Assert.False(page.RunCommand.CanExecute(null));
        Assert.Contains("No audio device", page.RunHint, StringComparison.Ordinal);
        page.IsFileMode = true;
        Assert.Contains("Choose or record audio", page.RunHint, StringComparison.Ordinal);
    }

    // A natively streaming recognizer (as Kyutai STT): a partial after the first second, a final plus the next partial after the second, the rest at the end.
    private sealed class StreamingRecognizer : ISpeechRecognizer
    {
        public Sharplight.Tasks.TaskClientMetadata Metadata { get; } = new(ModelKinds.SpeechRecognition, "fake-stt", "moshi");

        public int SampleRate => 24000;

        public Task<SpeechRecognitionResult> TranscribeAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null, CancellationToken cancellationToken = default)
            => throw new NotSupportedException();

        public IAsyncEnumerable<TranscriptionSegment> TranscribeStreamingAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null, CancellationToken cancellationToken = default)
            => throw new NotSupportedException();

        public async IAsyncEnumerable<SpeechRecognitionUpdate> TranscribeLiveAsync(IAsyncEnumerable<AudioBuffer> audio, SpeechRecognitionOptions? options = null,
            [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            static TimeSpan S(double seconds) => TimeSpan.FromSeconds(seconds);
            int buffers = 0;
            await foreach (var buffer in audio.WithCancellation(cancellationToken))
            {
                buffers++;
                if (buffers == 1)
                {
                    yield return new() { Kind = SpeechRecognitionUpdateKind.Partial, Text = "Hello", Start = S(0.1), End = S(0.6), Received = S(1), Language = "en" };
                }
                else if (buffers == 2)
                {
                    yield return new() { Kind = SpeechRecognitionUpdateKind.Final, Text = "Hello world.", Start = S(0.1), End = S(1.5), Received = S(2), Language = "en" };
                    yield return new() { Kind = SpeechRecognitionUpdateKind.Partial, Text = " How", Start = S(1.6), End = S(1.7), Received = S(2), Language = "en" };
                }
            }

            yield return new() { Kind = SpeechRecognitionUpdateKind.Final, Text = " How are you?", Start = S(1.6), End = S(2.4), Received = S(2.5), Language = "en" };
            yield return new() { Kind = SpeechRecognitionUpdateKind.Partial, Text = "", Start = S(2.5), End = S(2.5), Received = S(2.5) };
        }

        public object? GetService(Type serviceType, object? serviceKey = null) => null;

        public void Dispose()
        {
        }
    }

    [Fact]
    public async Task Speak_Synthesizes_AndPlaysSavesAndKeepsTheAudio()
    {
        using var services = new TestServices();
        Synthesizer(services, out var client);
        var page = new SpeakPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        Assert.False(page.RunCommand.CanExecute(null));
        Assert.Contains("Type the text", page.RunHint, StringComparison.Ordinal);

        page.InputText = "Hello from Sharplight.";
        Assert.True(page.RunCommand.CanExecute(null));
        page.RunCommand.Execute(null);
        await page.Queue.Items.Single().Completion.WaitAsync(TestContext.Current.CancellationToken);
        await WaitFor(() => page.HasResult);

        var (text, options, streaming) = Assert.Single(client.Requests);
        Assert.Equal("Hello from Sharplight.", text);
        Assert.False(streaming);
        Assert.Equal(0.4f, options!.Sampling.Temperature);
        Assert.Null(options.Voice);
        Assert.Contains("audio: 1.0 s", page.ResultSummary, StringComparison.Ordinal);
        var output = Assert.Single(page.Gallery.Items);
        Assert.Equal("speech.wav", output.Files[0].Name);
        var stored = TestWav.Read(output.Files[0].Path);
        Assert.Equal(24000, stored.SampleRate);
        Assert.Equal(24000, stored.FrameCount);

        await WaitFor(() => page.Player.HasAudio);
        Assert.Equal(output.Files[0].Path, page.Player.Path);
        Assert.Equal(1.0, page.Player.Duration, 6);
        await page.Player.TogglePlayCommand.ExecuteAsync(null);
        Assert.Equal(24000, Assert.Single(services.Audio.Played).FrameCount);
        Assert.False(page.Player.IsPlaying);

        services.Platform.SaveTo = services.Directory + "/saved.wav";
        await page.SaveCommand.ExecuteAsync(null);
        Assert.Equal(24000, TestWav.Read(services.Platform.SaveTo).SampleRate);

        // Restoring a history entry shows its text, options and audio again.
        var other = new SpeakPageViewModel(services.Services, new FakeNavigator());
        other.History.RestoreCommand.Execute(other.History.Items[0]);
        Assert.Equal("Hello from Sharplight.", other.InputText);
        Assert.True(other.HasResult);
    }

    [Fact]
    public async Task Speak_OffersTheVoicesOfTheModel_AndStreamsWhilePlaying()
    {
        using var services = new TestServices();
        Synthesizer(services, out var client);
        client.Voices = ["female_1", "male_1"];
        var page = new SpeakPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        await WaitFor(() => page.Panel.Parameters.First(parameter => parameter.Key == "voice").IsVisibleNow);

        var voice = page.Panel.Parameters.OfType<Sharplight.Studio.ViewModels.Inference.Parameters.ChoiceParameterViewModel>().First(parameter => parameter.Key == "voice");
        Assert.Equal(["Default voice", "female_1", "male_1"], voice.Choices.Select(choice => choice.Label));
        voice.Deserialize("male_1");
        page.Panel.Parameters.OfType<Sharplight.Studio.ViewModels.Inference.Parameters.BoolParameterViewModel>().Single().Value = true;
        page.InputText = "one two three";
        page.RunCommand.Execute(null);
        await page.Queue.Items.Single().Completion.WaitAsync(TestContext.Current.CancellationToken);

        var (_, options, streaming) = Assert.Single(client.Requests);
        Assert.True(streaming);
        Assert.Equal("male_1", options!.Voice);
        Assert.Equal(3, services.Audio.Streamed.Count);   // every streamed segment went to the one output stream
        Assert.Empty(services.Audio.Played);
        Assert.Contains(page.Gallery.Items[0].Facts, fact => fact.StartsWith("first audio", StringComparison.Ordinal));
        Assert.Contains("voice: male_1", page.Gallery.Items[0].Facts);
    }

    [Fact]
    public async Task Speak_SavesAVoiceFromTheReference_ListsItAndSpeaksWithIt()
    {
        using var services = new TestServices();
        Synthesizer(services, out var client);
        var page = new SpeakPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        string reference = Path.Combine(services.Directory, "reference.wav");
        TestWav.Write(reference, client.Tone(1));
        page.Panel.Parameters.OfType<Sharplight.Studio.ViewModels.Inference.Parameters.TextParameterViewModel>().First(parameter => parameter.Key == "reference").Deserialize(reference);
        page.Panel.Parameters.OfType<Sharplight.Studio.ViewModels.Inference.Parameters.TextParameterViewModel>().First(parameter => parameter.Key == "referencetext").Deserialize("some words");

        Assert.False(page.SaveVoiceCommand.CanExecute(null));
        page.VoiceName = "Anna";
        await WaitFor(() => page.SaveVoiceCommand.CanExecute(null));
        await page.SaveVoiceCommand.ExecuteAsync(null);

        Assert.Equal("Anna", Assert.Single(client.Cloned).Name);
        Assert.Equal("some words", client.Cloned[0].ReferenceText);
        Assert.Equal(["Anna"], page.VoiceLibrary.List("fake"));
        Assert.True(page.HasSavedVoices);
        var saved = page.Panel.Parameters.OfType<Sharplight.Studio.ViewModels.Inference.Parameters.ChoiceParameterViewModel>().First(parameter => parameter.Key == "savedvoice");
        Assert.Equal("Anna", saved.Value);

        page.InputText = "hello";
        page.RunCommand.Execute(null);
        await page.Queue.Items.Single().Completion.WaitAsync(TestContext.Current.CancellationToken);
        var (_, options, _) = Assert.Single(client.Requests);
        Assert.Equal("Anna", options!.Voice!.Profile!.Name);
        Assert.Equal([1f, 2f, 3f], options.Voice.Profile.Tensors["speaker"].ToFloats());

        await page.DeleteVoiceCommand.ExecuteAsync(null);
        Assert.Empty(page.VoiceLibrary.List());
        Assert.False(page.HasSavedVoices);
    }

    [Fact]
    public async Task Speak_KyutaiTtsWithAudioPrefixVoices_RecordsAndSavesVoices_AndTakesAnyGuidance()
    {
        using var services = new TestServices();
        var kyutai = new FakeSynthesizer("moshi") { VoiceArchitecture = "moshi-tts" };
        AddModel(services, "tts-0.75b-en-public", kyutai);
        services.Audio.OnRecorded = path => TestWav.Write(path, kyutai.Tone(2));
        var page = new SpeakPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        var guidance = page.Panel.Parameters.OfType<NumberParameterViewModel>().First(parameter => parameter.Key == "guidance");
        await WaitFor(() => guidance.IsVisibleNow);

        // Real CFG: any value from 1 (off), 2 by default; no diffusion steps.
        Assert.True(page.Traits.Guidance);
        Assert.False(page.Panel.Parameters.First(parameter => parameter.Key == "diffsteps").IsVisibleNow);
        Assert.Equal(2.0, guidance.Value);
        Assert.Equal((1.0, 5.0, 0.1), (guidance.Minimum, guidance.Maximum, guidance.Step));

        // The voice: a recording of the microphone (the reference), saved as a voice of the model's family.
        Assert.True(page.CanRecord);
        await page.ToggleReferenceRecordingCommand.ExecuteAsync(null);
        Assert.True(page.IsRecordingReference);
        await page.ToggleReferenceRecordingCommand.ExecuteAsync(null);
        string reference = page.Panel.GetText("reference");
        Assert.True(File.Exists(reference));
        page.VoiceName = "Me";
        await WaitFor(() => page.SaveVoiceCommand.CanExecute(null));
        await page.SaveVoiceCommand.ExecuteAsync(null);
        Assert.Equal(48000, Assert.Single(kyutai.Cloned).Recording.FrameCount);
        Assert.Equal(["Me"], page.VoiceLibrary.List("moshi-tts"));
        Assert.True(page.HasSavedVoices);
        Assert.True(page.Panel.Parameters.First(parameter => parameter.Key == "savedvoice").IsVisibleNow);

        guidance.Value = 3.7;
        page.InputText = "hello";
        page.RunCommand.Execute(null);
        await page.Queue.Items.Single().Completion.WaitAsync(TestContext.Current.CancellationToken);
        var (_, options, _) = Assert.Single(kyutai.Requests);
        Assert.Equal(3.7f, options!.GuidanceScale);
        Assert.Equal("Me", options.Voice!.Profile!.Name);

        // Without the saved voice the reference recording is the voice.
        page.Panel.Parameters.OfType<ChoiceParameterViewModel>().First(parameter => parameter.Key == "savedvoice").Deserialize("");
        page.RunCommand.Execute(null);
        await WaitFor(() => kyutai.Requests.Count == 2);
        Assert.Equal(48000, kyutai.Requests[1].Options!.Voice!.Recording!.FrameCount);
    }

    [Fact]
    public async Task Speak_DistilledKyutaiTts_OffersOnlyItsGuidanceScales_AndNoSavedVoices()
    {
        using var services = new TestServices();
        var kyutai = new FakeSynthesizer("moshi")
        {
            VoiceArchitecture = "moshi-tts",
            OffersCloner = false,
            GuidanceScales = [1f, 1.5f, 2f, 2.5f, 3f, 3.5f, 4f],
            Voices = ["expresso/ex03-ex01_happy_001_channel1_334s.wav"],
        };
        AddModel(services, "tts-1.6b-en_fr", kyutai);
        var page = new SpeakPageViewModel(services.Services, new FakeNavigator());
        page.VoiceLibrary.Save(await kyutai.CreateVoiceAsync("Other", kyutai.Tone(1), cancellationToken: TestContext.Current.CancellationToken));
        await page.ActivateAsync();
        var guidance = page.Panel.Parameters.OfType<NumberParameterViewModel>().First(parameter => parameter.Key == "guidance");
        await WaitFor(() => guidance.IsVisibleNow);

        Assert.Equal((1.0, 4.0, 0.5), (guidance.Minimum, guidance.Maximum, guidance.Step));
        Assert.Equal(2.0, guidance.Value);
        guidance.Deserialize("9");
        Assert.Equal(4.0, guidance.Value);

        // Its voice encoder is not released: a saved voice of the family is not offered.
        Assert.False(page.HasSavedVoices);
        Assert.False(page.Panel.Parameters.First(parameter => parameter.Key == "savedvoice").IsVisibleNow);
        Assert.True(page.Panel.Parameters.First(parameter => parameter.Key == "voice").IsVisibleNow);
    }

    [Fact]
    public async Task Speak_WithoutAPlayer_SaysSoAndOpensTheFile()
    {
        using var services = new TestServices();
        Synthesizer(services, out _);
        services.Audio.IsAvailable = false;
        var page = new SpeakPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        Assert.False(page.CanPlay);
        page.InputText = "hi";
        page.RunCommand.Execute(null);
        await page.Queue.Items.Single().Completion.WaitAsync(TestContext.Current.CancellationToken);
        await WaitFor(() => page.HasResult);

        await WaitFor(() => page.Player.HasAudio);
        await page.Player.TogglePlayCommand.ExecuteAsync(null);
        Assert.Contains("No audio device", page.Player.Message, StringComparison.Ordinal);
        Assert.Single(services.Platform.Opened);
        Assert.Empty(services.Audio.Played);
    }

    [Fact]
    public async Task Pages_OpenFromTheNavigation_AndFollowTheResidentModels()
    {
        using var services = new TestServices();
        var main = new MainWindowViewModel(services.Services);
        var model = Recognizer(services, out _);

        Assert.True(main.OpenKind(ModelKinds.SpeechRecognition, model));
        await WaitFor(() => ReferenceEquals(main.CurrentPage, main.Transcribe));
        Assert.Equal("whisper-tiny", main.Transcribe.SelectedModel?.Id);
        Assert.False(main.Speak.HasModels);

        Assert.True(main.OpenKind(ModelKinds.SpeechSynthesis, null));
        await WaitFor(() => ReferenceEquals(main.CurrentPage, main.Speak));
        Assert.False(main.OpenKind(ModelKinds.RobotAction, null));
        Assert.Contains(main.Pages, page => page is TranscribePageViewModel);
        Assert.Contains(main.Pages, page => page is SpeakPageViewModel);

        await services.Runtime.UnloadAsync("whisper-tiny");
        Assert.False(main.Transcribe.HasModels);
        Assert.False(main.Transcribe.RunCommand.CanExecute(null));
    }

    [Fact]
    public void SpeechKinds_AreRunnable_AndTheirCardsOpenThePages()
    {
        Assert.True(ModelKindCatalog.For(ModelKinds.SpeechRecognition).Runnable);
        Assert.True(ModelKindCatalog.For(ModelKinds.SpeechSynthesis).Runnable);
        Assert.False(ModelKindCatalog.For(ModelKinds.RobotAction).Runnable);

        using var services = new TestServices();
        var navigator = new FakeNavigator();
        var tasks = new ViewModels.Tasks.TasksPageViewModel(services.Services, navigator);
        var speech = tasks.Kinds.Single(card => card.Info.Id == ModelKinds.SpeechRecognition);
        Assert.Equal("Open transcribe", speech.OpenText);
        speech.OpenCommand.Execute(null);
        tasks.Kinds.Single(card => card.Info.Id == ModelKinds.SpeechSynthesis).OpenCommand.Execute(null);
        Assert.Equal(["page:speech-recognition", "page:speech-synthesis"], navigator.Visited);
    }

    [Fact]
    public void TranscriptFile_RendersTextSrtAndVtt()
    {
        var file = new TranscriptFile
        {
            Segments = [new(0, 1.234, " Hello "), new(3661.5, 3662, "World")],
        };
        Assert.Equal("Hello World", file.ToText());
        Assert.Equal("1\n00:00:00,000 --> 00:00:01,234\nHello\n\n2\n01:01:01,500 --> 01:01:02,000\nWorld\n\n", file.ToSrt());
        Assert.Equal("WEBVTT\n\n00:00:00.000 --> 00:00:01.234\nHello\n\n01:01:01.500 --> 01:01:02.000\nWorld\n\n", file.ToVtt());
        Assert.Equal("Only text", new TranscriptFile { Text = " Only text " }.ToText());
    }

    [Fact]
    public void TranscriptFile_VttCarriesWordTimes()
    {
        var file = new TranscriptFile
        {
            Segments = [new(0.5, 2, " Ask not what", Words: [new(" Ask", 0.5, 0.9), new(" not", 0.9, 1.2), new(" what", 1.25, 2)])],
        };
        Assert.Equal("WEBVTT\n\n00:00:00.500 --> 00:00:02.000\nAsk <00:00:00.900>not <00:00:01.250>what\n\n", file.ToVtt());
        Assert.Equal("1\n00:00:00,500 --> 00:00:02,000\nAsk not what\n\n", file.ToSrt());
    }
}
