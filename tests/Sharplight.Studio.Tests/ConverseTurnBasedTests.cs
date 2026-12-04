using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Speech;
using Sharplight.Studio.Models;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels.Inference;
using Sharplight.Studio.ViewModels.Speech;

namespace Sharplight.Studio.Tests;

/// <summary>
/// The Converse page with a chat model that holds a turn-based spoken conversation (#1193, <see cref="ModelCapabilities.SpeechConversation"/>: Qwen2.5-Omni):
/// it is offered beside the speech-to-speech models, with its voices, and live mode plays a reply that starts after the user's audio.
/// </summary>
public sealed class ConverseTurnBasedTests
{
    private const ModelCapabilities Omni = ModelCapabilities.Chat | ModelCapabilities.AudioInput | ModelCapabilities.SpeechOutput | ModelCapabilities.SpeechConversation;

    private static FakeModel Model(TestServices services, out FakeTurnConversation client)
    {
        client = new FakeTurnConversation();
        var model = new FakeModel("qwen2.5-omni", Omni) { OwnBuiltInVoices = ["Chelsie", "Ethan"] };
        model.Clients[typeof(ISpeechConversation)] = client;
        services.Runtime.Add(model);
        return model;
    }

    private static async Task WaitFor(Func<bool> condition)
    {
        for (int i = 0; i < 500 && !condition(); i++)
        {
            await Task.Delay(10, TestContext.Current.CancellationToken);
        }

        Assert.True(condition());
    }

    [Fact]
    public async Task Chat_models_that_hear_and_speak_are_offered_with_their_voices()
    {
        using var services = new TestServices();
        services.Runtime.Add(new FakeModel("plain-chat"));
        services.Runtime.Add(new FakeModel("speaks-only", ModelCapabilities.Chat | ModelCapabilities.SpeechOutput));
        var model = Model(services, out _);
        var page = new ConversePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();

        Assert.Equal(["qwen2.5-omni"], page.Picker.Models.Select(option => option.Id));
        Assert.Same(model, page.SelectedModel);
        Assert.True(page.IsTurnBased);
        await WaitFor(() => page.Voices.Count == 3);
        Assert.Equal([ConversePageViewModel.DefaultVoice, "Chelsie", "Ethan"], page.Voices);
        Assert.Equal(ConversePageViewModel.DefaultVoice, page.SelectedVoice);
        // Listening after the input and the frames per update do not apply to a turn-based model.
        Assert.False(page.Panel.Parameters.Single(parameter => parameter.Key == "listen").IsVisibleNow);
        Assert.False(page.Panel.Parameters.Single(parameter => parameter.Key == "chunk").IsVisibleNow);

        // A full-duplex model keeps them and has no voice picker.
        var moshi = new FakeModel("moshiko") { Kind = ModelKinds.SpeechToSpeech };
        moshi.Clients[typeof(ISpeechConversation)] = new FakeSpeechConversation();
        services.Runtime.Add(moshi);
        page.SelectModel(moshi);
        Assert.False(page.IsTurnBased);
        Assert.Equal([ConversePageViewModel.DefaultVoice], page.Voices);
        Assert.True(page.Panel.Parameters.Single(parameter => parameter.Key == "listen").IsVisibleNow);
    }

    [Fact]
    public async Task Sleeping_models_list_their_voices_once_loaded()
    {
        using var services = new TestServices();
        var model = Model(services, out _);
        model.State = ResidentState.Sleeping;
        var page = new ConversePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        Assert.True(page.IsTurnBased);
        Assert.Equal(0, model.OwnVoiceListings);
        Assert.Equal([ConversePageViewModel.DefaultVoice], page.Voices);
    }

    [Fact]
    public async Task Live_answers_after_the_user_stops_in_the_chosen_voice_without_counting_the_wait_as_lag()
    {
        using var services = new TestServices();
        Model(services, out var client);
        // The model thinks for 1.5 s after the user stops: longer than the lag tolerance, but the reply's playback keeps up.
        client.AnswerDelay = TimeSpan.FromSeconds(1.5);
        var page = new ConversePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        await WaitFor(() => page.Voices.Contains("Ethan"));
        page.SelectedVoice = "Ethan";

        page.RunCommand.Execute(null);
        var item = page.Queue.Items.Single();
        await WaitFor(() => services.Audio.LastStream is not null && page.IsMicrophoneOpen);
        Assert.Contains("Stop talking", page.LiveStatus, StringComparison.Ordinal);
        services.Audio.LastStream!.Speak(1.0);
        await Task.Delay(100, TestContext.Current.CancellationToken);
        Assert.Equal("", page.TranscriptText);

        page.StopTalkingCommand.Execute(null);
        Assert.Equal("The model is answering…", page.LiveStatus);
        await item.Completion.WaitAsync(TestContext.Current.CancellationToken);
        Assert.Equal(RunStatus.Completed, item.Status);

        Assert.Equal("Ethan", client.LastOptions!.Voice);
        Assert.Equal(24000, client.ReceivedSamples);
        Assert.Equal("Hello", page.TranscriptText);
        Assert.False(page.IsFallingBehind, page.LagWarning);
        Assert.Contains("answer after:", page.ResultSummary, StringComparison.Ordinal);
        Assert.DoesNotContain("first reply", page.ResultSummary, StringComparison.Ordinal);
        Assert.Equal(0.6, services.Audio.Streamed.Sum(buffer => buffer.Duration.TotalSeconds), 2);

        var output = Assert.Single(page.Gallery.Items);
        Assert.Equal(3 * FakeTurnConversation.Chunk, TestWav.Read(output.Files[0].Path).Samples.Length);
        // The words are timed from the end of the user's audio.
        Assert.Equal("00:01.0\tHello\n", await File.ReadAllTextAsync(output.Files[1].Path, TestContext.Current.CancellationToken));

        // The history keeps the voice.
        var reopened = new ConversePageViewModel(services.Services, new FakeNavigator());
        await reopened.ActivateAsync();
        reopened.History.RestoreCommand.Execute(reopened.History.Items[0]);
        Assert.Equal("Ethan", reopened.SelectedVoice);
    }

    [Fact]
    public async Task Recording_keeps_the_reply_without_the_silence_of_the_clip()
    {
        using var services = new TestServices();
        Model(services, out var client);
        var page = new ConversePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        string path = services.Directory + "/question.wav";
        TestWav.Write(path, new AudioBuffer(new float[32000], 16000));
        Assert.True(await page.SetAudioAsync(path));

        page.RunCommand.Execute(null);
        var item = page.Queue.Items.Single();
        await item.Completion.WaitAsync(TestContext.Current.CancellationToken);
        Assert.Equal(RunStatus.Completed, item.Status);
        Assert.Null(client.LastOptions!.Voice);
        Assert.Contains("reply: 0.6 s", page.ResultSummary, StringComparison.Ordinal);
        Assert.False(page.IsFallingBehind);
        var reply = TestWav.Read(Assert.Single(page.Gallery.Items).Files[0].Path);
        Assert.Equal(3 * FakeTurnConversation.Chunk, reply.Samples.Length);
        Assert.All(reply.Samples.ToArray(), sample => Assert.Equal(0.25f, sample, 3));
    }
}
