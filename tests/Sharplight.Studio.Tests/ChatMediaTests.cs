using Avalonia.VisualTree;
using Avalonia.Input;
using Avalonia.Headless;
using Sharplight.Audio;
using Sharplight.ImageGeneration;
using Sharplight.Models;
using Sharplight.Speech;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels.Chat;

namespace Sharplight.Studio.Tests;

/// <summary>Chat with voice (dictation, reading aloud) and pictures (<c>/image</c>) over fake task clients.</summary>
public sealed class ChatMediaTests
{
    private static ConversationViewModel Create(TestServices services, ChatMediaViewModel media, Func<ILoadedModel?> model) =>
        new(new Conversation(), services.Services, model, _ => { }, media);

    private static FakeModel Chat(TestServices services) => services.Runtime.Add(new FakeModel("qwen3"));

    private static FakeModel Recognizer(TestServices services, string id = "whisper-tiny")
    {
        var model = new FakeModel(id) { Kind = ModelKinds.SpeechRecognition };
        model.Clients[typeof(ISpeechRecognizer)] = new FakeRecognizer();
        return services.Runtime.Add(model);
    }

    private static FakeModel Synthesizer(TestServices services, out FakeSynthesizer client, string id = "outetts")
    {
        client = new FakeSynthesizer();
        var model = new FakeModel(id) { Kind = ModelKinds.SpeechSynthesis };
        model.Clients[typeof(ISpeechSynthesizer)] = client;
        return services.Runtime.Add(model);
    }

    private static FakeModel Painter(TestServices services, out FakeImageGenerator client, string id = "sdxl-turbo")
    {
        client = new FakeImageGenerator();
        var model = new FakeModel(id) { Kind = ModelKinds.ImageGeneration };
        model.Clients[typeof(IImageGenerator)] = client;
        return services.Runtime.Add(model);
    }

    private static void RecordsAWav(TestServices services)
        => services.Audio.OnRecorded = path => TestWav.Write(path, new AudioBuffer(new float[16000], 16000));

    [Fact]
    public async Task Dictation_RecordsTheMicrophone_AndPutsTheTranscriptIntoThePrompt()
    {
        using var services = new TestServices();
        var chatModel = Chat(services);
        Recognizer(services);
        RecordsAWav(services);
        var media = new ChatMediaViewModel(services.Services);
        var chat = Create(services, media, () => chatModel);
        Assert.True(media.CanDictate);

        chat.InputText = "Please";
        await chat.DictateCommand.ExecuteAsync(null);
        Assert.True(media.IsRecording);
        await chat.DictateCommand.ExecuteAsync(null);

        Assert.False(media.IsRecording);
        Assert.False(media.IsTranscribing);
        Assert.Equal("Please And so, my fellow Americans, ask not what your country can do for you.", chat.InputText);
        Assert.Empty(chatModel.Inputs);   // dictation fills the box, the user sends
    }

    [Fact]
    public async Task DictationShortcut_Held_IsPushToTalk_AndIgnoresTheKeysRepeats()
    {
        using var services = new TestServices();
        var chatModel = Chat(services);
        Recognizer(services);
        RecordsAWav(services);
        var media = new ChatMediaViewModel(services.Services);
        var chat = Create(services, media, () => chatModel);
        var clock = new ManualTime();
        var shortcut = new DictationShortcut(clock);

        await shortcut.KeyDownAsync(chat);
        Assert.True(media.IsRecording);
        Assert.True(shortcut.IsDown);
        clock.Advance(TimeSpan.FromMilliseconds(200));
        await shortcut.KeyDownAsync(chat);   // key repeat: does not finish the recording
        Assert.True(media.IsRecording);
        clock.Advance(TimeSpan.FromMilliseconds(300));
        await shortcut.KeyUpAsync();

        Assert.False(media.IsRecording);
        Assert.False(shortcut.IsDown);
        Assert.Equal("And so, my fellow Americans, ask not what your country can do for you.", chat.InputText);
        await shortcut.KeyUpAsync();   // the release of a second key of the gesture
        Assert.False(media.IsRecording);
    }

    [Fact]
    public async Task DictationShortcut_Tapped_IsHandsFree_UntilTheNextPress()
    {
        using var services = new TestServices();
        var chatModel = Chat(services);
        Recognizer(services);
        RecordsAWav(services);
        var media = new ChatMediaViewModel(services.Services);
        var chat = Create(services, media, () => chatModel);
        var clock = new ManualTime();
        var shortcut = new DictationShortcut(clock);

        await shortcut.KeyDownAsync(chat);
        clock.Advance(TimeSpan.FromMilliseconds(120));
        await shortcut.KeyUpAsync();
        Assert.True(media.IsRecording);   // a tap keeps listening

        clock.Advance(TimeSpan.FromSeconds(5));
        await shortcut.KeyDownAsync(chat);   // the next press finishes
        Assert.False(media.IsRecording);
        Assert.Equal("And so, my fellow Americans, ask not what your country can do for you.", chat.InputText);
        clock.Advance(TimeSpan.FromSeconds(1));
        await shortcut.KeyUpAsync();   // its release starts nothing
        Assert.False(media.IsRecording);
    }

    [Fact]
    public async Task DictationShortcut_EscapeCancels_ALostReleaseKeepsListening_AndNothingHappensWithoutAModel()
    {
        using var services = new TestServices();
        var chatModel = Chat(services);
        var media = new ChatMediaViewModel(services.Services);
        var chat = Create(services, media, () => chatModel);
        var clock = new ManualTime();
        var shortcut = new DictationShortcut(clock);

        await shortcut.KeyDownAsync(chat);   // no speech-to-text model: the key is not the page's
        Assert.False(shortcut.IsDown);
        Assert.False(media.IsRecording);
        Assert.Null(chat.Notice);
        Assert.False(await shortcut.CancelAsync(chat));

        Recognizer(services);
        RecordsAWav(services);
        await shortcut.KeyDownAsync(chat);
        clock.Advance(TimeSpan.FromSeconds(1));
        shortcut.Forget();   // the window lost the keyboard: the release never arrives
        await shortcut.KeyUpAsync();
        Assert.True(media.IsRecording);

        chat.InputText = "Please";
        Assert.True(await shortcut.CancelAsync(chat));
        Assert.False(media.IsRecording);
        Assert.Equal("Please", chat.InputText);
    }

    [Fact]
    public async Task DictationShortcut_ReleasedWhileTheMicrophoneOpens_FinishesOnceItIsOpen()
    {
        using var services = new TestServices();
        var chatModel = Chat(services);
        Recognizer(services);
        RecordsAWav(services);
        var media = new ChatMediaViewModel(services.Services);
        var chat = Create(services, media, () => chatModel);
        var clock = new ManualTime();
        var shortcut = new DictationShortcut(clock);
        Task? release = null;
        services.Audio.OnStarting = () =>
        {
            clock.Advance(TimeSpan.FromMilliseconds(600));
            release = shortcut.KeyUpAsync();
            Assert.False(media.IsRecording);
        };

        await shortcut.KeyDownAsync(chat);
        Assert.NotNull(release);
        await release;

        Assert.False(media.IsRecording);
        Assert.Equal("And so, my fellow Americans, ask not what your country can do for you.", chat.InputText);
    }

    [Fact]
    public Task DictationShortcut_OnTheWindow_TapStartsEscapeCancels_AndAHeldKeyTranscribesOnRelease() => HeadlessApp.RunAsync(async () =>
    {
        using var services = new TestServices();
        Chat(services);
        Recognizer(services);
        RecordsAWav(services);
        var page = new ChatPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        var chat = page.Current!;
        // A manual clock (#2799): on a loaded machine the tap's release came more than DictationShortcut.Hold after its press and counted as a hold.
        var clock = new ManualTime();
        var window = new Avalonia.Controls.Window { Width = 1280, Height = 900, Content = new Views.ChatPage(clock) { DataContext = page } };
        window.Show();
        try
        {
            await HeadlessApp.RenderAsync(window);
            var input = window.GetVisualDescendants().OfType<Avalonia.Controls.TextBox>().Single(box => box.Name == "Input");
            input.Focus();
            const RawInputModifiers Gesture = RawInputModifiers.Control | RawInputModifiers.Shift;

            // A tap starts a hands-free dictation; the held key's repeats and the release change nothing.
            window.KeyPressQwerty(PhysicalKey.Space, Gesture);
            Assert.True(page.Media.IsRecording);
            window.KeyPressQwerty(PhysicalKey.Space, Gesture);
            Assert.True(page.Media.IsRecording);
            window.KeyReleaseQwerty(PhysicalKey.Space, Gesture);
            Assert.True(page.Media.IsRecording);

            window.KeyPressQwerty(PhysicalKey.Escape, RawInputModifiers.None);
            Assert.False(page.Media.IsRecording);
            Assert.Equal("", chat.InputText);   // no space typed, nothing transcribed

            // Held: the release of a modifier ends the press and transcribes.
            window.KeyPressQwerty(PhysicalKey.Space, RawInputModifiers.Meta | RawInputModifiers.Shift);
            Assert.True(page.Media.IsRecording);
            clock.Advance(DictationShortcut.Hold + TimeSpan.FromMilliseconds(100));
            window.KeyReleaseQwerty(PhysicalKey.MetaLeft, RawInputModifiers.Shift);
            await WaitFor(() => chat.InputText.Length > 0);
            Assert.False(page.Media.IsRecording);
            Assert.Equal("And so, my fellow Americans, ask not what your country can do for you.", chat.InputText);
        }
        finally
        {
            window.Close();
        }
    });

    [Fact]
    public async Task Dictation_WithoutAMicrophoneOrAModel_SaysWhy()
    {
        using var services = new TestServices();
        var chat = Create(services, new ChatMediaViewModel(services.Services), () => null);
        Assert.False(chat.Media!.CanDictate);
        await chat.DictateCommand.ExecuteAsync(null);
        Assert.Contains("speech-to-text", chat.Notice, StringComparison.Ordinal);

        Recognizer(services);
        services.Audio.IsAvailable = false;
        await chat.DictateCommand.ExecuteAsync(null);
        Assert.Equal("No audio device.", chat.Notice);
    }

    [Fact]
    public async Task ReadAloud_SpeaksTheAnswerSentenceBySentence_WithoutMarkup_AndStreamsThePlayback()
    {
        using var services = new TestServices();
        var chatModel = Chat(services);
        chatModel.Script.Clear();
        chatModel.Script.Add(ChatStreamUpdate.Content("**Hello** there, see [docs](http://x.y).\n\n```cs\nvar x = 1;\n```\n\n- done"));
        chatModel.Script.Add(ChatStreamUpdate.Finished(new MessageStats { PromptTokens = 1, CompletionTokens = 5 }));
        Synthesizer(services, out var tts);
        var media = new ChatMediaViewModel(services.Services) { ReadAloud = true };
        Assert.True(services.Settings.Current.Voice.ReadAloud);
        var chat = Create(services, media, () => chatModel);

        chat.InputText = "hi";
        await chat.SendCommand.ExecuteAsync(null);
        await WaitFor(() => services.Audio.Streamed.Count > 0 && !media.IsSpeaking);

        Assert.Equal(["Hello there, see docs.", "done"], tts.Requests.Select(request => request.Text));   // the code block is not read
        Assert.All(tts.Requests, request => Assert.True(request.Streaming));
        Assert.Equal(5, services.Audio.Streamed.Count);
    }

    [Fact]
    public async Task ReadAloud_StartsWhileTheAnswerIsGenerated_AndPlaysTheSentencesInOrder()
    {
        using var services = new TestServices();
        var chatModel = Chat(services);
        chatModel.Script.Clear();
        chatModel.Script.Add(ChatStreamUpdate.Content("The first sentence is here. And the sec"));
        chatModel.Script.Add(ChatStreamUpdate.Content("ond one follows! A third"));
        chatModel.Script.Add(ChatStreamUpdate.Content(" one ends it"));
        chatModel.Script.Add(ChatStreamUpdate.Finished(new MessageStats { PromptTokens = 1, CompletionTokens = 9 }));
        chatModel.Gate = new TaskCompletionSource();
        Synthesizer(services, out var tts);
        tts.LabelChunks = true;
        var media = new ChatMediaViewModel(services.Services) { ReadAloud = true };
        var chat = Create(services, media, () => chatModel);

        chat.InputText = "hi";
        var sending = chat.SendCommand.ExecuteAsync(null);

        // The first sentence is spoken while the model still generates (the stream waits on the gate).
        await WaitFor(() => services.Audio.Streamed.Count == 5);
        Assert.True(chat.IsGenerating);
        Assert.True(media.IsSpeaking);
        Assert.Equal(["The first sentence is here."], tts.Requests.Select(request => request.Text));

        chatModel.Gate.SetResult();
        await sending;
        await WaitFor(() => !media.IsSpeaking);

        Assert.Equal(["The first sentence is here.", "And the second one follows!", "A third one ends it"], tts.Requests.Select(request => request.Text));
        Assert.All(tts.Requests, request => Assert.Null(request.Options));
        var played = services.Audio.Streamed.Select(chunk => ((int)chunk.Samples.Span[0], (int)chunk.Samples.Span[1])).ToList();
        Assert.Equal([(1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (2, 0), (2, 1), (2, 2), (2, 3), (2, 4), (3, 0), (3, 1), (3, 2), (3, 3), (3, 4)], played);
    }

    [Fact]
    public async Task ReadAloud_Stop_OrAFailedAnswer_EndsTheSpeech_AndTheNextAnswerReplacesIt()
    {
        using var services = new TestServices();
        var chatModel = Chat(services);
        chatModel.Script.Clear();
        chatModel.Script.Add(ChatStreamUpdate.Content("The first sentence is here. "));
        chatModel.Script.Add(ChatStreamUpdate.Content("This one is never read"));
        chatModel.Script.Add(ChatStreamUpdate.Finished(new MessageStats { PromptTokens = 1, CompletionTokens = 9 }));
        chatModel.Gate = new TaskCompletionSource();
        Synthesizer(services, out var tts);
        var media = new ChatMediaViewModel(services.Services) { ReadAloud = true };
        var chat = Create(services, media, () => chatModel);

        // Stop while the answer is generated: nothing more is read, the answer still completes.
        chat.InputText = "hi";
        var sending = chat.SendCommand.ExecuteAsync(null);
        await WaitFor(() => tts.Requests.Count == 1 && media.IsSpeaking);
        media.StopSpeaking();
        await WaitFor(() => !media.IsSpeaking);
        chatModel.Gate.SetResult();
        await sending;
        Assert.Single(tts.Requests);
        Assert.Contains("never read", chat.Messages[1].Content, StringComparison.Ordinal);

        // A failed answer stops reading.
        chatModel.Script[^1] = ChatStreamUpdate.Finished(new MessageStats(), "the device was lost");
        chatModel.Gate = new TaskCompletionSource();
        chat.InputText = "again";
        sending = chat.SendCommand.ExecuteAsync(null);
        await WaitFor(() => tts.Requests.Count == 2);
        chatModel.Gate.SetResult();
        await sending;
        await WaitFor(() => !media.IsSpeaking);
        Assert.Equal(2, tts.Requests.Count);

        // A new answer replaces the one being read.
        chatModel.Script[^1] = ChatStreamUpdate.Finished(new MessageStats { PromptTokens = 1, CompletionTokens = 9 });
        chatModel.Gate = new TaskCompletionSource();
        var first = media.BeginSpeaking(chatModel, _ => { })!;
        first.Append("An answer nobody finishes. ");
        await WaitFor(() => tts.Requests.Count == 3);
        var second = media.BeginSpeaking(chatModel, _ => { })!;
        await first.Playback.WaitAsync(TestContext.Current.CancellationToken);
        Assert.True(media.IsSpeaking);
        second.Append("The next answer. ");
        second.Complete();
        await second.Playback.WaitAsync(TestContext.Current.CancellationToken);
        Assert.False(media.IsSpeaking);
        Assert.Equal("The next answer.", tts.Requests[^1].Text);
    }

    [Fact]
    public async Task ReadAloud_PrefersTheChatModelsOwnVoice_AndFallsBackToTheChosenModel()
    {
        using var services = new TestServices();
        var spoken = new AudioBuffer(new float[480], 24000);
        var chatModel = services.Runtime.Add(new FakeModel("minicpm-o", ModelCapabilities.Chat | ModelCapabilities.SpeechOutput) { OwnAudio = [spoken, spoken] });
        Synthesizer(services, out var tts);
        tts.Voices = ["af_heart"];
        var media = new ChatMediaViewModel(services.Services) { ReadAloud = true };
        await media.RefreshVoicesAsync();
        media.SelectedVoice = "af_heart";
        var chat = Create(services, media, () => chatModel);

        // The voice rides on the chat request; the model's audio is played, nothing goes to the chosen model, and the model's hold ends after playback.
        chat.InputText = "hi";
        await chat.SendCommand.ExecuteAsync(null);
        await WaitFor(() => !media.IsSpeaking && services.Audio.Streamed.Count == 2);
        Assert.NotNull(chatModel.Inputs[^1].Voice);
        Assert.Null(chatModel.Inputs[^1].Voice!.Name);   // the chosen voice belongs to the chosen model
        Assert.Empty(tts.Requests);
        Assert.Same(spoken, services.Audio.Streamed[0]);
        await WaitFor(() => chatModel.OwnVoiceHolds == 0);

        // The model ignores the voice (no companions after all): the chosen model reads the sentences, with the chosen voice.
        chatModel.OwnAudio = null;
        chat.InputText = "again";
        await chat.SendCommand.ExecuteAsync(null);
        await WaitFor(() => !media.IsSpeaking && tts.Requests.Count > 0);
        Assert.Equal("Hello there!", Assert.Single(tts.Requests).Text);
        Assert.Equal("af_heart", tts.Requests[0].Options!.Voice);

        // Its voice fails to start: the chosen model reads too.
        chatModel.OwnVoiceFailure = new InvalidOperationException("token2wav is missing");
        chat.InputText = "once more";
        await chat.SendCommand.ExecuteAsync(null);
        await WaitFor(() => !media.IsSpeaking && tts.Requests.Count == 2);

        // A plain chat model gets no voice on its requests.
        var plain = services.Runtime.Add(new FakeModel("qwen3"));
        var plainChat = Create(services, media, () => plain);
        plainChat.InputText = "hi";
        await plainChat.SendCommand.ExecuteAsync(null);
        Assert.Null(plain.Inputs[^1].Voice);

        // A chat model with a voice of its own reads even without a speech-synthesis model; a failed voice is reported then.
        using var alone = new TestServices();
        var speaking = alone.Runtime.Add(new FakeModel("minicpm-o", ModelCapabilities.Chat | ModelCapabilities.SpeechOutput) { OwnAudio = [spoken] });
        var aloneMedia = new ChatMediaViewModel(alone.Services) { ReadAloud = true };
        Assert.True(aloneMedia.CanReadAloud);
        Assert.False(aloneMedia.CanSpeak);
        Assert.Null(aloneMedia.BeginSpeaking(new FakeModel("qwen3"), _ => { }));   // nothing can read
        var aloneChat = Create(alone, aloneMedia, () => speaking);
        aloneChat.InputText = "hi";
        await aloneChat.SendCommand.ExecuteAsync(null);
        await WaitFor(() => !aloneMedia.IsSpeaking && alone.Audio.Streamed.Count == 1);

        speaking.OwnVoiceFailure = new InvalidOperationException("token2wav is missing");
        string? notice = null;
        var answer = aloneMedia.BeginSpeaking(speaking, text => notice ??= text)!;
        answer.OwnVoice!.Decline(speaking.OwnVoiceFailure);
        answer.Complete();
        await answer.Playback.WaitAsync(TestContext.Current.CancellationToken);
        Assert.Contains("token2wav is missing", notice, StringComparison.Ordinal);

        // Stopping releases what the model holds for its audio.
        speaking.OwnVoiceFailure = null;
        var stopped = aloneMedia.BeginSpeaking(speaking, _ => { })!;
        int holds = 0;
        stopped.OwnVoice!.Attach(Silence(TestContext.Current.CancellationToken), new Releaser(() => holds++));
        aloneMedia.StopSpeaking();
        await stopped.Playback.WaitAsync(TestContext.Current.CancellationToken);
        Assert.Equal(1, holds);
    }

    [Fact]
    public async Task OwnVoice_LeaseIsReleasedWithItsLastHolder_AndALateAttachIsReleasedAtOnce()
    {
        int released = 0;
        var lease = new SharedLease(new Releaser(() => released++));
        var hold = lease.Share();
        lease.Dispose();
        Assert.Equal(0, released);   // the spoken answer still holds it
        hold.Dispose();
        hold.Dispose();
        Assert.Equal(1, released);

        var voice = new ChatVoice();
        voice.Dispose();
        int late = 0;
        voice.Attach(Silence(TestContext.Current.CancellationToken), new Releaser(() => late++));
        Assert.Equal(1, late);
        Assert.Null(await voice.Audio);
    }

    private static async IAsyncEnumerable<AudioBuffer> Silence([System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        await Task.Delay(Timeout.Infinite, cancellationToken).ConfigureAwait(false);
        yield break;
    }

    [Fact]
    public async Task ReadAloudButton_SpeaksAMessage_AndStopsWhileSpeaking()
    {
        using var services = new TestServices();
        var chatModel = Chat(services);
        Synthesizer(services, out var tts);
        var media = new ChatMediaViewModel(services.Services);
        var chat = Create(services, media, () => chatModel);
        chat.InputText = "hi";
        await chat.SendCommand.ExecuteAsync(null);
        Assert.Empty(tts.Requests);   // off by default

        tts.StepWork = TimeSpan.FromMilliseconds(20);
        var speaking = chat.ReadAloudCommand.ExecuteAsync(chat.Messages[1]);
        await WaitFor(() => media.IsSpeaking);
        await chat.ReadAloudCommand.ExecuteAsync(chat.Messages[1]);   // a second click stops
        await speaking;
        Assert.False(media.IsSpeaking);
        Assert.True(services.Audio.Streamed.Count < 3);
    }

    [Fact]
    public async Task ReadAloud_OffersTheVoicesOfTheModel_UsesTheChosenOne_AndRemembersIt()
    {
        using var services = new TestServices();
        var chatModel = Chat(services);
        Synthesizer(services, out var tts);
        tts.Voices = ["af_heart", "bm_george"];
        var media = new ChatMediaViewModel(services.Services);
        await media.RefreshVoicesAsync();
        Assert.True(media.HasVoices);
        Assert.Equal([ChatMediaViewModel.DefaultVoice, "af_heart", "bm_george"], media.Voices);
        Assert.Equal(ChatMediaViewModel.DefaultVoice, media.SelectedVoice);
        var chat = Create(services, media, () => chatModel);
        chat.InputText = "hi";
        await chat.SendCommand.ExecuteAsync(null);

        await chat.ReadAloudCommand.ExecuteAsync(chat.Messages[1]);
        Assert.Null(tts.Requests[0].Options);   // the model's own voice

        media.SelectedVoice = "bm_george";
        Assert.Equal("bm_george", services.Settings.Current.Voice.SynthesisVoice);
        await chat.ReadAloudCommand.ExecuteAsync(chat.Messages[1]);
        Assert.Equal("bm_george", tts.Requests[1].Options!.Voice);

        // A new chat window starts with the remembered voice; a model without that voice falls back without forgetting it.
        var again = new ChatMediaViewModel(services.Services);
        await again.RefreshVoicesAsync();
        Assert.Equal("bm_george", again.SelectedVoice);
        tts.Voices = ["other"];
        await again.RefreshVoicesAsync();
        Assert.Equal(ChatMediaViewModel.DefaultVoice, again.SelectedVoice);
        Assert.Equal("bm_george", services.Settings.Current.Voice.SynthesisVoice);

        // A model that offers no voices shows no choice.
        tts.Voices = [];
        await again.RefreshVoicesAsync();
        Assert.False(again.HasVoices);
    }

    [Fact]
    public async Task ImageCommand_StoresThePictureInTheConversation_AndKeepsItOutOfTheChatModel()
    {
        using var services = new TestServices();
        var chatModel = Chat(services);
        Painter(services, out var generator);
        var media = new ChatMediaViewModel(services.Services);
        var chat = Create(services, media, () => chatModel);

        chat.InputText = "/image a lighthouse at dusk";
        await chat.SendCommand.ExecuteAsync(null);

        Assert.Empty(chatModel.Inputs);   // not a chat request
        Assert.Equal("a lighthouse at dusk", Assert.Single(generator.Requests).Request.Prompt);
        Assert.Equal(2, chat.Messages.Count);
        var picture = chat.Messages[1];
        var attachment = Assert.Single(picture.Attachments);
        Assert.True(attachment.IsImage);
        Assert.Equal(AttachmentKind.GeneratedImage, attachment.Record.Kind);
        Assert.Equal(0x89, attachment.ImageData![0]);   // PNG
        Assert.Contains("sdxl-turbo", picture.Content, StringComparison.Ordinal);
        Assert.Equal("a lighthouse at dusk", chat.Conversation.Title);

        // Stored with the conversation, picture included.
        var stored = await services.Conversations.LoadAsync(chat.Id);
        Assert.Equal(AttachmentKind.GeneratedImage, Assert.Single(stored!.Messages.Single(message => message.Role == ChatRole.Assistant).Attachments).Kind);
        Assert.True(stored.Messages.Single(message => message.Role == ChatRole.User).ImageRequest);

        // A following chat message does not carry the picture or its request to the language model.
        chat.InputText = "Thanks, now tell me a joke";
        await chat.SendCommand.ExecuteAsync(null);
        var input = Assert.Single(chatModel.Inputs);
        Assert.DoesNotContain(input.Messages, message => message.Text.Contains("lighthouse", StringComparison.Ordinal) || message.Images.Count > 0);
        Assert.Equal("Thanks, now tell me a joke", input.Messages.Last().Text);
    }

    [Fact]
    public async Task ImageCommand_WithoutAnImageModel_OrAPrompt_ExplainsWhatToDo()
    {
        using var services = new TestServices();
        var chatModel = Chat(services);
        var media = new ChatMediaViewModel(services.Services);
        var chat = Create(services, media, () => chatModel);
        chat.InputText = "/image a cat";
        await chat.SendCommand.ExecuteAsync(null);
        Assert.Contains("image-generation model", chat.Notice, StringComparison.Ordinal);
        Assert.Empty(chat.Messages);

        Painter(services, out _);
        chat.InputText = "/image";
        await chat.SendCommand.ExecuteAsync(null);
        Assert.Contains("Describe the picture", chat.Notice, StringComparison.Ordinal);
        Assert.Empty(chat.Messages);

        Assert.False(ConversationViewModel.TryParseImageCommand("/imagine something", out _));
        Assert.True(ConversationViewModel.TryParseImageCommand("/IMAGE  a cat ", out var prompt));
        Assert.Equal("a cat", prompt);
    }

    [Fact]
    public async Task RegeneratingAPicture_AddsAVersion_AndAFailureIsShownOnTheMessage()
    {
        using var services = new TestServices();
        var chatModel = Chat(services);
        var painter = Painter(services, out _);
        var media = new ChatMediaViewModel(services.Services);
        var chat = Create(services, media, () => chatModel);
        chat.InputText = "/image a cat";
        await chat.SendCommand.ExecuteAsync(null);

        await chat.RegenerateCommand.ExecuteAsync(chat.Messages[1]);
        Assert.Equal(2, chat.Messages[1].VersionCount);
        Assert.Empty(chatModel.Inputs);

        painter.Clients.Clear();
        await chat.RegenerateCommand.ExecuteAsync(chat.Messages[1]);
        Assert.Equal(3, chat.Messages[1].VersionCount);
        Assert.True(chat.Messages[1].HasError);
        Assert.Empty(chat.Messages[1].Attachments);
    }

    [Fact]
    public void TheChosenModels_AreRemembered_AndRestoredWhenTheyAreResidentAgain()
    {
        using var services = new TestServices();
        Recognizer(services, "whisper-a");
        Recognizer(services, "whisper-b");
        var media = new ChatMediaViewModel(services.Services);
        Assert.Equal("whisper-a", media.Recognizers.SelectedModel!.Id);
        media.Recognizers.SelectedModel = media.Recognizers.Models[1];
        Assert.Equal("whisper-b", services.Settings.Current.Voice.RecognitionModel);

        var again = new ChatMediaViewModel(services.Services);
        Assert.Equal("whisper-b", again.Recognizers.SelectedModel!.Id);

        // A remembered model that is not resident yet is chosen when it appears, and the fallback is not remembered.
        services.Settings.Update(settings => settings with { Voice = settings.Voice with { SynthesisModel = "kokoro" } });
        var third = new ChatMediaViewModel(services.Services);
        Synthesizer(services, out _, "outetts");
        Assert.Equal("outetts", third.Synthesizers.SelectedModel!.Id);
        Assert.Equal("kokoro", services.Settings.Current.Voice.SynthesisModel);
        Synthesizer(services, out _, "kokoro");
        Assert.Equal("outetts", third.Synthesizers.SelectedModel!.Id);   // an existing choice is not taken away
    }

    [Theory]
    [InlineData("# Title\n\nSome *emphasis* and `code`.", "Title Some emphasis and code.")]
    [InlineData("1. one\n2. two", "one two")]
    [InlineData("| a | b |\n|---|---|\n| 1 | 2 |", ", a , b , , 1 , 2 ,")]
    [InlineData("```py\nprint(1)\n```", "")]
    public void SpeakableText_DropsMarkup(string markdown, string spoken) => Assert.Equal(spoken, SpeakableText.From(markdown));

    private static async Task WaitFor(Func<bool> condition)
    {
        for (int i = 0; i < 500 && !condition(); i++)
        {
            await Task.Delay(10, TestContext.Current.CancellationToken);
        }

        Assert.True(condition());
    }
}
