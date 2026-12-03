using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.ViewModels.Inference;
using Sharplight.Studio.ViewModels.Speech;

namespace Sharplight.Studio.Tests;

/// <summary>
/// The Converse page end to end on the tiny random Moshi of #21 (artifact <c>models/moshi-tiny-and-refs-issue-21.tar.gz</c> in <c>~/models/s2s</c>; skipped without it): the
/// library's kind of the folder, a live conversation through the engine's microphone stream (fake audio device) and a clip answered whole.
/// </summary>
[Collection(LargeModelCollection.Name)]
public sealed class ConversePageRealTests
{
    private const string TinyMoshi = "s2s/tiny-moshi";
    private const int FrameSamples = 1920;

    private static float[] Tone(int rate, double seconds)
        => [.. Enumerable.Range(0, (int)(rate * seconds)).Select(i => 0.2f * MathF.Sin(2 * MathF.PI * 220 * i / rate))];

    [Fact]
    public async Task Live_TalksToTinyMoshi_ThroughTheMicrophoneStream()
    {
        string path = RealStudioSession.Require(TinyMoshi);
        Assert.Equal(ModelKinds.SpeechToSpeech, ModelInspector.Inspect(path).Kind);
        using var session = new RealStudioSession();
        var ct = TestContext.Current.CancellationToken;
        await session.LoadAsync("tiny-moshi", path, ModelKinds.SpeechToSpeech, ct);
        // One second of "speech" at 24 kHz: 12.5 frames, padded to 13.
        session.Audio.Microphone = Tone(24000, 1.0);

        var page = new ConversePageViewModel(session.Services, new Fakes.FakeNavigator());
        await page.ActivateAsync();
        Assert.Equal("tiny-moshi", page.SelectedModel?.Id);
        Assert.True(page.IsLiveMode);
        page.Panel.Apply(new Dictionary<string, string> { ["listen"] = "1", ["chunk"] = "2", ["seed"] = "7" });
        page.RunCommand.Execute(null);
        await RealStudioSession.WaitFor(() => page.IsTalking);
        page.StopTalkingCommand.Execute(null);
        var item = await RealStudioSession.FinishAsync(page);
        Assert.Equal(RunStatus.Completed, item.Status);

        var output = Assert.Single(page.Gallery.Items);
        var reply = TestWav.Read(output.Files.Single(file => file.Name == ConversePageViewModel.ReplyName).Path);
        Assert.Equal(24000, reply.SampleRate);
        // 13 frames of the user plus 1 s (12.5, so 13 frames) of listening; a stream ends up to one frame before the whole-clip reply (MoshiTests: the last delayed frame).
        Assert.InRange(reply.Samples.Length, 25 * FrameSamples, 26 * FrameSamples);
        Assert.Equal(0, reply.Samples.Length % FrameSamples);
        Assert.Equal(24000, TestWav.Read(output.Files.Single(file => file.Name == ConversePageViewModel.InputName).Path).Samples.Length);
        Assert.True(page.HasResult);
        // The model's audio went to the speaker as it was produced.
        Assert.Equal(reply.Samples.Length, session.Audio.Played.Count);
    }

    [Fact]
    public void Inspector_TellsKyutaiSttFoldersFromMoshi()
    {
        Assert.Equal(ModelKinds.SpeechToSpeech, ModelInspector.Inspect(RealStudioSession.Require(TinyMoshi)).Kind);
        // #875: the same importer opens the delayed-streams STT releases (the package's config.json, dep_q 0).
        Assert.Equal(ModelKinds.SpeechRecognition, ModelInspector.Inspect(RealStudioSession.Require("s2s/stt-1b-en_fr")).Kind);
    }

    [Fact]
    public async Task Recording_AnswersAClip_WithTinyMoshi_TheSameForTheSameSeed()
    {
        string path = RealStudioSession.Require(TinyMoshi);
        using var session = new RealStudioSession();
        var ct = TestContext.Current.CancellationToken;
        await session.LoadAsync("tiny-moshi", path, ModelKinds.SpeechToSpeech, ct);
        string clip = Path.Combine(session.Directory, "clip.wav");
        TestWav.Write(clip, new AudioBuffer(Tone(16000, 1.0), 16000));

        var page = new ConversePageViewModel(session.Services, new Fakes.FakeNavigator());
        await page.ActivateAsync();
        Assert.True(await page.SetAudioAsync(clip));
        page.Panel.Apply(new Dictionary<string, string> { ["listen"] = "1", ["seed"] = "11" });
        float[] First()
            => TestWav.Read(page.Gallery.Items[0].Files.Single(file => file.Name == ConversePageViewModel.ReplyName).Path).Samples.ToArray();

        page.RunCommand.Execute(null);
        Assert.Equal(RunStatus.Completed, (await RealStudioSession.FinishAsync(page)).Status);
        var first = First();
        string text = page.TranscriptText;
        Assert.Equal(26 * FrameSamples, first.Length);
        Assert.Contains("x real time", page.ResultSummary, StringComparison.Ordinal);

        page.RunCommand.Execute(null);
        Assert.Equal(RunStatus.Completed, (await RealStudioSession.FinishAsync(page)).Status);
        Assert.Equal(2, page.Gallery.Items.Count);
        Assert.Equal(first, First());
        Assert.Equal(text, page.TranscriptText);
    }
}
