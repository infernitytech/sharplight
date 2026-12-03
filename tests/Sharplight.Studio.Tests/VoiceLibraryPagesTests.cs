using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Speech;
using Sharplight.Studio.Models;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels.Audio;
using Sharplight.Studio.ViewModels.Chat;
using Sharplight.Studio.ViewModels.Inference;
using Sharplight.Studio.ViewModels.Inference.Parameters;
using Sharplight.Studio.ViewModels.Speech;

namespace Sharplight.Studio.Tests;

/// <summary>
/// Voices from recordings for MiniCPM-o 4.5's token2wav and chat voice in Studio (#1205): the Audio page's voice picker, voice creation and deletion for a codec that
/// decodes in voices, the chat's own-voice picker, and the Speak page not offering voices it cannot take.
/// </summary>
public sealed class VoiceLibraryPagesTests
{
    private static async Task WaitFor(Func<bool> condition)
    {
        for (int i = 0; i < 400 && !condition(); i++)
        {
            await Task.Delay(10, TestContext.Current.CancellationToken);
        }

        Assert.True(condition());
    }

    private static ChoiceParameterViewModel Choice(ParameterPanelViewModel panel, string key) => panel.Parameters.OfType<ChoiceParameterViewModel>().First(parameter => parameter.Key == key);

    private static FakeModel Codec(TestServices services, FakeVoicedCodec codec)
    {
        var model = new FakeModel("minicpmo-token2wav") { Kind = ModelKinds.AudioCodec };
        model.Clients[typeof(IAudioCodec)] = codec;
        return services.Runtime.Add(model);
    }

    [Fact]
    public async Task Audio_VoicedCodec_CreatesAVoiceFromTheInput_DecodesInTheChosenVoice_AndDeletesIt()
    {
        using var services = new TestServices();
        var codec = new FakeVoicedCodec();
        Codec(services, codec);
        var page = new AudioPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        await WaitFor(() => page.IsVoicedCodec);

        // The codec's own voices, the default first; a saved voice of another family is not offered.
        page.VoiceLibrary.Save(new VoiceProfile { Name = "Other", Architecture = "cosyvoice3", Tensors = new Dictionary<string, VoiceTensor> { ["x"] = VoiceTensor.From([1f]) } });
        await page.RefreshCodecVoicesAsync(page.SelectedModel, null);
        var voice = Choice(page.Panel, "codecvoice");
        Assert.True(voice.IsVisibleNow);
        Assert.Equal(["", "female"], voice.Choices.Select(choice => choice.Value));
        Assert.True(page.CanCloneCodecVoice);
        Assert.False(page.IsSavedCodecVoiceChosen);

        // A voice from the input recording: saved in the library, then streamed from there by the decoder (AddVoice, not VoiceLibrary.Load), and chosen.
        string input = Path.Combine(services.Directory, "speaker.wav");
        TestWav.Write(input, new AudioBuffer(Enumerable.Repeat(0.5f, 8000).ToArray(), 8000));
        Assert.True(await page.SetAudioAsync(input));
        Assert.False(page.SaveCodecVoiceCommand.CanExecute(null));
        page.CodecVoiceName = "Anna";
        await WaitFor(() => page.SaveCodecVoiceCommand.CanExecute(null));
        await page.SaveCodecVoiceCommand.ExecuteAsync(null);
        Assert.Equal("", page.Notice);
        Assert.Equal("Anna", Assert.Single(codec.Cloned).Name);
        Assert.Equal(["Anna"], page.VoiceLibrary.List("fake-token2wav"));
        Assert.Equal(["Anna"], codec.AddedFromLibrary);
        Assert.Equal("Anna", voice.Value);
        Assert.Contains(voice.Choices, choice => choice.Value == "Anna" && choice.Label == "Anna (saved)");
        Assert.True(page.IsSavedCodecVoiceChosen);

        // The round trip decodes in the chosen voice.
        page.RunCommand.Execute(null);
        await page.Queue.Items.Single().Completion.WaitAsync(TestContext.Current.CancellationToken);
        Assert.Equal(["Anna"], codec.Decoded);
        Assert.Contains("voice: Anna", page.ResultSummary);

        // A saved voice the (reloaded) decoder does not hold yet joins it from the library before decoding.
        codec.RemoveVoice("Anna");
        page.RunCommand.Execute(null);
        await WaitFor(() => codec.Decoded.Count == 2);
        Assert.Equal(["Anna", "Anna"], codec.AddedFromLibrary);

        // A built-in voice decodes without the library; the default is the codec's default.
        voice.Deserialize("female");
        Assert.False(page.IsSavedCodecVoiceChosen);
        page.RunCommand.Execute(null);
        await WaitFor(() => codec.Decoded.Count == 3);
        Assert.Equal("female", codec.Decoded[2]);
        voice.Deserialize("");
        page.RunCommand.Execute(null);
        await WaitFor(() => codec.Decoded.Count == 4);
        Assert.Equal("default", codec.Decoded[3]);

        // Deleting the saved voice removes it from the library, the decoder and the choices.
        voice.Deserialize("Anna");
        Assert.True(page.DeleteCodecVoiceCommand.CanExecute(null));
        await page.DeleteCodecVoiceCommand.ExecuteAsync(null);
        Assert.Empty(page.VoiceLibrary.List("fake-token2wav"));
        Assert.DoesNotContain("Anna", codec.Voices);
        Assert.DoesNotContain(voice.Choices, choice => choice.Value == "Anna");
        Assert.Equal(["Other"], page.VoiceLibrary.List());
    }

    [Fact]
    public async Task Audio_VoicedCodecWithoutCloning_OffersItsVoicesButNoCreation_AndPlainCodecsNoVoices()
    {
        using var services = new TestServices();
        var codec = new FakeVoicedCodec { SupportsCloning = false };
        Codec(services, codec);
        var page = new AudioPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        await WaitFor(() => page.IsVoicedCodec);
        Assert.False(page.CanCloneCodecVoice);
        Assert.True(Choice(page.Panel, "codecvoice").IsVisibleNow);
        page.CodecVoiceName = "Anna";
        Assert.False(page.SaveCodecVoiceCommand.CanExecute(null));

        // A codec without voices (EnCodec, Mimi, ...): no voice choice.
        await page.RefreshCodecVoicesAsync(new FakeModel("mimi") { Kind = ModelKinds.AudioCodec, Clients = { [typeof(IAudioCodec)] = new FakePlainCodec() } }, null);
        Assert.False(page.IsVoicedCodec);
        Assert.False(Choice(page.Panel, "codecvoice").IsVisibleNow);
    }

    [Fact]
    public async Task Chat_OwnVoice_ListsTheModelsAndSavedVoices_CreatesOneFromARecording_SpeaksWithIt_AndDeletesIt()
    {
        using var services = new TestServices();
        var spoken = new AudioBuffer(new float[480], 24000);
        var library = new VoiceLibrary(services.Storage.Current);
        var chatModel = services.Runtime.Add(new FakeModel("minicpm-o", ModelCapabilities.Chat | ModelCapabilities.SpeechOutput)
        {
            OwnAudio = [spoken],
            OwnBuiltInVoices = ["default", "male"],
            OwnVoiceLibrary = library,
        });
        services.Audio.OnRecorded = path => TestWav.Write(path, new AudioBuffer(new float[16000], 16000));
        var media = new ChatMediaViewModel(services.Services) { ReadAloud = true };
        Assert.True(media.HasOwnVoiceModel);
        Assert.False(media.OwnVoicesLoaded);
        Assert.Equal([ChatMediaViewModel.DefaultVoice], media.OwnVoices);
        Assert.Equal(0, chatModel.OwnVoiceListings);   // listing loads the speech models: only on request

        await media.LoadOwnVoicesCommand.ExecuteAsync(null);
        Assert.True(media.OwnVoicesLoaded);
        Assert.True(media.CanCreateOwnVoice);
        Assert.Equal([ChatMediaViewModel.DefaultVoice, "male"], media.OwnVoices);

        // A new voice from a microphone recording: saved in the library by the model, then listed and chosen.
        await media.ToggleOwnVoiceRecordingCommand.ExecuteAsync(null);
        Assert.True(media.IsRecordingOwnVoice);
        await media.ToggleOwnVoiceRecordingCommand.ExecuteAsync(null);
        Assert.True(File.Exists(media.OwnVoiceRecording));
        media.OwnVoiceName = "Me";
        await WaitFor(() => media.SaveOwnVoiceCommand.CanExecute(null));
        await media.SaveOwnVoiceCommand.ExecuteAsync(null);
        Assert.Equal("", media.OwnVoiceNotice);
        Assert.Equal(16000, Assert.Single(chatModel.OwnVoicesCreated).Recording.FrameCount);
        Assert.Equal(["Me"], library.List("fake-token2wav"));
        Assert.Contains("Me", media.OwnVoices);
        Assert.Equal("Me", media.SelectedOwnVoice);
        Assert.Equal("Me", services.Settings.Current.Voice.ChatModelVoice);
        Assert.True(media.IsSavedOwnVoiceChosen);

        // Answers are spoken in the chosen voice.
        var chat = new ConversationViewModel(new Conversation(), services.Services, () => chatModel, _ => { }, media);
        chat.InputText = "hi";
        await chat.SendCommand.ExecuteAsync(null);
        await WaitFor(() => !media.IsSpeaking && services.Audio.Streamed.Count == 1);
        Assert.Equal("Me", chatModel.Inputs[^1].Voice!.Name);

        // A built-in voice is not deletable; the saved one is, and the default takes over.
        media.SelectedOwnVoice = "male";
        Assert.False(media.DeleteOwnVoiceCommand.CanExecute(null));
        media.SelectedOwnVoice = "Me";
        await media.DeleteOwnVoiceCommand.ExecuteAsync(null);
        Assert.Empty(library.List());
        Assert.DoesNotContain("Me", media.OwnVoices);
        Assert.Equal(ChatMediaViewModel.DefaultVoice, media.SelectedOwnVoice);
        Assert.Null(services.Settings.Current.Voice.ChatModelVoice);

        chat.InputText = "again";
        await chat.SendCommand.ExecuteAsync(null);
        await WaitFor(() => !media.IsSpeaking && services.Audio.Streamed.Count == 2);
        Assert.Null(chatModel.Inputs[^1].Voice!.Name);
    }

    [Fact]
    public async Task Chat_OwnVoice_RemembersTheVoice_AndAModelThatTakesNoRecordingsOffersNoCreation()
    {
        using var services = new TestServices();
        services.Settings.Update(current => current with { Voice = current.Voice with { ChatModelVoice = "male" } });
        var chatModel = services.Runtime.Add(new FakeModel("minicpm-o", ModelCapabilities.Chat | ModelCapabilities.SpeechOutput) { OwnBuiltInVoices = ["default", "male"] });
        var media = new ChatMediaViewModel(services.Services);

        // Asked for by name before the voices are listed.
        Assert.Equal("male", media.SelectedOwnVoice);
        await media.LoadOwnVoicesCommand.ExecuteAsync(null);
        Assert.Equal("male", media.SelectedOwnVoice);
        Assert.False(media.CanCreateOwnVoice);

        // A plain chat model offers no own voice.
        using var plain = new TestServices();
        plain.Runtime.Add(new FakeModel("qwen3"));
        Assert.False(new ChatMediaViewModel(plain.Services).HasOwnVoiceModel);
        Assert.Equal(1, chatModel.OwnVoiceListings);
    }

    [Fact]
    public async Task Speak_OffersNoSavedVoicesItsModelCannotTake_SuchAsToken2WavCaches()
    {
        using var services = new TestServices();
        var library = new VoiceLibrary(services.Storage.Current);
        library.Save(new VoiceProfile { Name = "Big", Architecture = "minicpmo-token2wav", Tensors = new Dictionary<string, VoiceTensor> { ["x"] = VoiceTensor.From([1f]) } });
        library.Save(new VoiceProfile { Name = "Anna", Architecture = "fake", Tensors = new Dictionary<string, VoiceTensor> { ["speaker"] = VoiceTensor.From([1f]) } });
        var synthesizer = new FakeModel("cosyvoice3") { Kind = ModelKinds.SpeechSynthesis, State = ResidentState.Loading };
        synthesizer.Clients[typeof(ISpeechSynthesizer)] = new FakeSynthesizer();
        services.Runtime.Add(synthesizer);
        var page = new SpeakPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();

        // Not resident yet: its family is unknown, so no saved voice is offered (a token2wav voice would be read whole when chosen).
        await page.RefreshSavedVoicesAsync(null);
        Assert.False(page.HasSavedVoices);
        Assert.Equal([""], Choice(page.Panel, "savedvoice").Choices.Select(choice => choice.Value));

        // Resident: the voices of its family only.
        synthesizer.State = ResidentState.Ready;
        await page.RefreshSavedVoicesAsync(null);
        Assert.Equal(["", "Anna"], Choice(page.Panel, "savedvoice").Choices.Select(choice => choice.Value));
    }
}
