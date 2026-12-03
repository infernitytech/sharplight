using Sharplight.Audio;
using Sharplight.Hub;
using Sharplight.Models;
using Sharplight.Speech;
using Sharplight.Studio.Models;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels.Inference;
using Sharplight.Studio.ViewModels.Inference.Parameters;
using Sharplight.Studio.ViewModels.Speech;

namespace Sharplight.Studio.Tests;

/// <summary>The Converse page (speech to speech) over a fake conversation model and a fake microphone.</summary>
public sealed class ConversePageTests
{
    private static FakeModel Conversation(TestServices services, out FakeSpeechConversation client)
    {
        client = new FakeSpeechConversation();
        var model = new FakeModel("moshiko") { Kind = ModelKinds.SpeechToSpeech };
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

    private static void Set(ConversePageViewModel page, string key, double value)
        => page.Panel.Parameters.OfType<NumberParameterViewModel>().Single(parameter => parameter.Key == key).Value = value;

    private static void Set(ConversePageViewModel page, string key, bool value)
        => page.Panel.Parameters.OfType<BoolParameterViewModel>().Single(parameter => parameter.Key == key).Value = value;

    [Fact]
    public void Kind_IsRunnable_AndDiscoverHasItsTask()
    {
        var info = ModelKindCatalog.For(ModelKinds.SpeechToSpeech);
        Assert.True(info.Runnable);
        Assert.Equal([ModelTask.SpeechToSpeech], info.Tasks);
        Assert.Same(info, ModelKindCatalog.For(ModelTask.SpeechToSpeech));
        Assert.Equal("Speech to speech", ModelTaskTitles.Title(ModelTask.SpeechToSpeech));
        Assert.Equal(ModelTask.SpeechToSpeech, ModelTasks.From(null, "moshi", "kyutai/moshiko-pytorch-bf16"));
    }

    [Fact]
    public async Task Live_StreamsTheMicrophone_PlaysTheReply_AndKeepsTheConversation()
    {
        using var services = new TestServices();
        Conversation(services, out var client);
        var page = new ConversePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        Assert.True(page.IsLiveMode);
        Assert.True(page.RunCommand.CanExecute(null));
        Assert.Equal("", page.RunHint);
        Set(page, "listen", 0.5);
        Set(page, "chunk", 2);

        page.RunCommand.Execute(null);
        var item = page.Queue.Items.Single();
        Assert.True(page.IsLive);
        await WaitFor(() => services.Audio.LastStream is not null && page.IsMicrophoneOpen);
        var microphone = services.Audio.LastStream!;
        Assert.Equal(24000, microphone.SampleRate);
        Assert.True(page.IsTalking);

        microphone.Speak(1.0);
        await WaitFor(() => page.TranscriptText == "Hi there");
        Assert.StartsWith("Listening", page.LiveStatus, StringComparison.Ordinal);
        Assert.False(page.IsFallingBehind);

        page.StopTalkingCommand.Execute(null);
        Assert.True(microphone.IsStopped);
        await item.Completion.WaitAsync(TestContext.Current.CancellationToken);
        Assert.Equal(RunStatus.Completed, item.Status);
        Assert.False(page.IsLive);
        Assert.False(page.IsTalking);

        var options = client.LastOptions!;
        Assert.Equal(2, options.ChunkFrames);
        Assert.Equal(TimeSpan.FromSeconds(0.5), options.ListenAfter);
        // The model's own sampling: nothing but the seed is set.
        Assert.Equal(new Sharplight.Llm.SamplingOptions(), options.AudioSampling with { Seed = null });

        // The model's audio went to the player as it arrived: 1 s of the user plus 0.5 s of listening.
        Assert.Equal(1.5, services.Audio.Streamed.Sum(buffer => buffer.Duration.TotalSeconds), 2);
        Assert.Equal("Hi there", page.TranscriptText);
        Assert.True(page.HasResult);
        Assert.Contains("conversation: 1.5 s", page.ResultSummary, StringComparison.Ordinal);

        var output = Assert.Single(page.Gallery.Items);
        Assert.Equal([ConversePageViewModel.ReplyName, ConversePageViewModel.TranscriptName, ConversePageViewModel.InputName], output.Files.Select(file => file.Name));
        var reply = TestWav.Read(output.Files[0].Path);
        Assert.Equal(24000, reply.SampleRate);
        Assert.Equal(36000, reply.Samples.Length);
        Assert.Equal(24000, TestWav.Read(output.Files[2].Path).Samples.Length);
        string lines = await File.ReadAllTextAsync(output.Files[1].Path, TestContext.Current.CancellationToken);
        Assert.Equal("00:00.0\tHi\n00:00.1\tthere\n", lines);
        Assert.Equal("Live conversation", Assert.Single(page.History.Items).Title);

        // Saving the reply and the text.
        string target = services.Directory + "/reply.wav";
        services.Platform.SaveTo = target;
        await page.SaveCommand.ExecuteAsync(null);
        Assert.Equal(36000, TestWav.Read(target).Samples.Length);
        await page.CopyCommand.ExecuteAsync(null);
        Assert.Equal("Hi there", services.Platform.Copied.Single());
    }

    [Fact]
    public async Task Live_SaysWhenTheDeviceCannotKeepUp()
    {
        using var services = new TestServices();
        Conversation(services, out var client);
        // 0.6 s of compute per 80 ms update: three updates of the user's 0.24 s take 1.8 s.
        client.UpdateDelay = TimeSpan.FromSeconds(0.6);
        var page = new ConversePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        Set(page, "listen", 0);
        Set(page, "chunk", 1);

        page.RunCommand.Execute(null);
        var item = page.Queue.Items.Single();
        await WaitFor(() => services.Audio.LastStream is not null);
        services.Audio.LastStream!.Speak(0.24);
        page.StopTalkingCommand.Execute(null);
        await item.Completion.WaitAsync(TestContext.Current.CancellationToken);

        Assert.True(page.IsFallingBehind);
        Assert.Contains("cannot keep up", page.LagWarning, StringComparison.Ordinal);
        Assert.Contains("behind:", page.ResultSummary, StringComparison.Ordinal);
    }

    [Fact]
    public void IsBehind_AllowsOneUpdatesLatencyAndASecond()
    {
        var chunk = TimeSpan.FromMilliseconds(320);
        Assert.False(ConversePageViewModel.IsBehind(TimeSpan.FromSeconds(2.3), TimeSpan.FromSeconds(2), chunk, out var lag));
        Assert.Equal(TimeSpan.FromSeconds(0.3), lag);
        Assert.False(ConversePageViewModel.IsBehind(TimeSpan.FromSeconds(3.3), TimeSpan.FromSeconds(2), chunk, out _));
        Assert.True(ConversePageViewModel.IsBehind(TimeSpan.FromSeconds(3.4), TimeSpan.FromSeconds(2), chunk, out lag));
        Assert.Equal(TimeSpan.FromSeconds(1.4), lag);
        // Ahead of real time (the listening after the user runs as fast as the device can).
        Assert.False(ConversePageViewModel.IsBehind(TimeSpan.FromSeconds(3), TimeSpan.FromSeconds(6), chunk, out _));
    }

    [Fact]
    public async Task Recording_AnswersAClip_WithTheChosenSampling_AndRestoresFromHistory()
    {
        using var services = new TestServices();
        Conversation(services, out var client);
        var page = new ConversePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        page.IsRecordingMode = true;
        Assert.False(page.RunCommand.CanExecute(null));
        Assert.Contains("Choose or record a clip", page.RunHint, StringComparison.Ordinal);

        string path = services.Directory + "/hello.wav";
        TestWav.Write(path, new AudioBuffer(new float[32000], 16000));
        Assert.True(await page.SetAudioAsync(path));
        Assert.True(page.IsRecordingMode);
        Assert.Contains("2.0 s", page.AudioSummary, StringComparison.Ordinal);
        Assert.True(page.RunCommand.CanExecute(null));

        // Own sampling shows the four numbers and replaces the model's settings whole.
        var audioTemperature = page.Panel.Parameters.Single(parameter => parameter.Key == "audiotemp");
        Assert.False(audioTemperature.IsVisibleNow);
        Set(page, "modelsampling", false);
        Assert.True(audioTemperature.IsVisibleNow);
        Set(page, "audiotemp", 0.6);
        Set(page, "texttopk", 10);
        Set(page, "listen", 1);
        page.Panel.Parameters.OfType<TextParameterViewModel>().Single(parameter => parameter.Key == "seed").Value = "42";

        page.RunCommand.Execute(null);
        var item = page.Queue.Items.Single();
        await item.Completion.WaitAsync(TestContext.Current.CancellationToken);
        Assert.Equal(RunStatus.Completed, item.Status);
        var options = client.LastOptions!;
        Assert.Equal(0.6f, options.AudioSampling.Temperature, 4);
        Assert.Equal(250, options.AudioSampling.TopK);
        Assert.Equal(1f, options.AudioSampling.TopP);
        Assert.Equal(42, options.AudioSampling.Seed);
        Assert.Equal(10, options.TextSampling.TopK);
        Assert.Equal(42, options.TextSampling.Seed);
        Assert.Equal(TimeSpan.FromSeconds(1), options.ListenAfter);
        Assert.Equal(48000, client.ReceivedSamples);

        Assert.Equal("Hi there", page.TranscriptText);
        Assert.True(page.HasResult);
        Assert.Contains("conversation: 3.0 s", page.ResultSummary, StringComparison.Ordinal);
        Assert.Contains("x real time", page.ResultSummary, StringComparison.Ordinal);
        Assert.False(page.IsFallingBehind);
        var run = Assert.Single(page.History.Items);
        Assert.Equal("hello.wav", run.Title);

        // A new page restores the run: its options and its reply.
        var reopened = new ConversePageViewModel(services.Services, new FakeNavigator());
        reopened.Panel.ResetToDefaultsCommand.Execute(null);
        reopened.History.RestoreCommand.Execute(reopened.History.Items[0]);
        Assert.Equal("Hi there", reopened.TranscriptText);
        Assert.True(reopened.HasResult);
        Assert.False(reopened.Panel.GetBool("modelsampling"));
        Assert.Equal(0.6, reopened.Panel.GetNumber("audiotemp"), 4);
    }

    [Fact]
    public async Task Failures_AreShown_AndLiveNeedsAMicrophone()
    {
        using var services = new TestServices();
        var model = new FakeModel("broken") { Kind = ModelKinds.SpeechToSpeech };
        services.Runtime.Add(model);
        var page = new ConversePageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        page.RunCommand.Execute(null);
        var item = page.Queue.Items.Single();
        await item.Completion.WaitAsync(TestContext.Current.CancellationToken);
        Assert.Equal(RunStatus.Failed, item.Status);
        Assert.NotEqual("", page.Notice);
        Assert.False(page.IsLive);
        Assert.Empty(page.Gallery.Items);

        services.Audio.IsAvailable = false;
        var noMic = new ConversePageViewModel(services.Services, new FakeNavigator());
        await noMic.ActivateAsync();
        Assert.False(noMic.RunCommand.CanExecute(null));
        Assert.Contains("No audio device", noMic.RunHint, StringComparison.Ordinal);
    }
}
