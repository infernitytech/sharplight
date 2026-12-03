using Sharplight.Audio;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Compatibility;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels;
using Sharplight.Studio.ViewModels.Chat;
using Sharplight.Studio.ViewModels.Models;
using Sharplight.Vision;

namespace Sharplight.Studio.Tests;

/// <summary>
/// Chat audio input (#846): WAV recordings attach to messages only for models with <see cref="ModelCapabilities.AudioInput"/>, become audio parts of
/// the engine request and round-trip with the conversation; a GGUF language model's audio tower (MiniCPM-o's audio GGUF) reaches the load request as
/// the <c>audio</c> auxiliary file and the library's capabilities.
/// </summary>
public sealed class ChatAudioTests
{
    private const ModelCapabilities Listener = ModelCapabilities.Chat | ModelCapabilities.AudioInput;

    static ChatAudioTests() => LoadOptionsViewModel.EstimateDelay = TimeSpan.FromMilliseconds(1);

    private static ConversationViewModel Create(TestServices services, Func<ILoadedModel?> model) =>
        new(new Conversation(), services.Services, model, _ => { });

    /// <summary>A 1.5 s mono 16 kHz WAV file.</summary>
    private static byte[] Wav(double seconds = 1.5)
    {
        var samples = new float[(int)(16000 * seconds)];
        for (int i = 0; i < samples.Length; i++)
        {
            samples[i] = 0.25f * MathF.Sin(i * 0.05f);
        }

        using var stream = new MemoryStream();
        TestWav.Write(stream, new AudioBuffer(samples, 16000));
        return stream.ToArray();
    }

    [Fact]
    public async Task AWavFile_BecomesAnAudioPart_AndRoundTripsWithTheConversation()
    {
        using var services = new TestServices();
        using var dir = new TempDir();
        var model = services.Runtime.Add(new FakeModel("minicpm-o", Listener));
        var chat = Create(services, () => model);
        var wav = Wav();
        string path = dir.File("question.wav");
        await File.WriteAllBytesAsync(path, wav, TestContext.Current.CancellationToken);

        Assert.True(chat.SupportsAudio);
        await chat.AddFilesAsync([path]);
        var attachment = Assert.Single(chat.Attachments);
        Assert.Equal((true, false, false, "question.wav", "0:02"), (attachment.IsAudio, attachment.IsImage, attachment.IsDocument, attachment.Name, attachment.Detail));
        Assert.False(chat.AudioNotSupported);

        chat.InputText = "What is said here?";
        await chat.SendCommand.ExecuteAsync(null);

        var message = Assert.Single(Assert.Single(model.Inputs).Messages);
        var audio = Assert.Single(message.Audio);
        Assert.Equal("wav", audio.Format);
        Assert.Equal(wav, audio.Data);
        Assert.Empty(message.Images);
        var turn = ChatRequestMapper.ToTurn(message);
        Assert.Equal(["text", "audio"], turn.Parts!.Select(part => part.Type));
        Assert.Equal(wav, turn.Parts![1].Audio!.Bytes.ToArray());
        Assert.Equal("wav", turn.Parts![1].Audio!.Format);

        var stored = (await services.Conversations.LoadAsync(chat.Id))!.Messages.Single(record => record.Role == ChatRole.User).Attachments.Single();
        Assert.Equal((AttachmentKind.Audio, "audio/wav"), (stored.Kind, stored.MediaType));
        Assert.Equal(wav, stored.Data);
        Assert.Equal(1.5, stored.DurationSeconds!.Value, 3);
        var shown = new MessageViewModel((await services.Conversations.LoadAsync(chat.Id))!.Messages.Single(record => record.Role == ChatRole.User), 1, 1);
        Assert.True(Assert.Single(shown.Attachments).IsAudio);
    }

    [Fact]
    public async Task Recordings_AreRefused_AndNotOffered_ForModelsThatDoNotListen()
    {
        using var services = new TestServices();
        using var dir = new TempDir();
        var model = services.Runtime.Add(new FakeModel("text-only", ModelCapabilities.Chat | ModelCapabilities.Vision));
        var chat = Create(services, () => model);
        string path = dir.File("question.wav");
        await File.WriteAllBytesAsync(path, Wav(), TestContext.Current.CancellationToken);

        Assert.False(chat.SupportsAudio);
        Assert.False(chat.CanRecordAudio);
        Assert.DoesNotContain("WAV", chat.AttachTip);
        await chat.AddFilesAsync([path]);
        Assert.Empty(chat.Attachments);
        Assert.Contains("cannot listen to recordings", chat.Notice);

        services.Platform.PickedFiles = [];
        await chat.AttachCommand.ExecuteAsync(null);
        Assert.DoesNotContain(services.Platform.LastFilters.Where(filter => filter.Name != "All files").SelectMany(filter => filter.Patterns), pattern => pattern == "*.wav");
    }

    [Fact]
    public async Task ThePicker_OffersWavFiles_AndTheMicrophoneRecordsIntoAnAttachment_ForAListeningModel()
    {
        using var services = new TestServices();
        var model = services.Runtime.Add(new FakeModel("minicpm-o", Listener));
        var chat = Create(services, () => model);

        services.Platform.PickedFiles = [];
        await chat.AttachCommand.ExecuteAsync(null);
        Assert.Contains("*.wav", services.Platform.LastFilters.SelectMany(filter => filter.Patterns));
        Assert.Contains("WAV", chat.AttachTip);
        Assert.True(chat.CanRecordAudio);

        var wav = Wav(0.5);
        services.Audio.OnRecorded = path => File.WriteAllBytes(path, wav);
        await chat.RecordAudioCommand.ExecuteAsync(null);
        Assert.True(chat.IsRecordingAudio);
        await chat.RecordAudioCommand.ExecuteAsync(null);
        Assert.False(chat.IsRecordingAudio);
        var attachment = Assert.Single(chat.Attachments);
        Assert.True(attachment.IsAudio);
        Assert.Equal(wav, attachment.Record.Data);
    }

    [Fact]
    public void NotAWavFile_IsRefusedWithANotice()
    {
        using var services = new TestServices();
        var model = services.Runtime.Add(new FakeModel("minicpm-o", Listener));
        var chat = Create(services, () => model);
        Assert.False(chat.AddAudio([1, 2, 3, 4], "broken.wav"));
        Assert.Empty(chat.Attachments);
        Assert.Contains("broken.wav", chat.Notice);
    }

    [Fact]
    public async Task AModelSwitch_WithARecordingInTheComposer_BlocksSending()
    {
        using var services = new TestServices();
        var listener = services.Runtime.Add(new FakeModel("minicpm-o", Listener));
        var other = services.Runtime.Add(new FakeModel("qwen"));
        ILoadedModel current = listener;
        var chat = Create(services, () => current);
        Assert.True(chat.AddAudio(Wav(), "a.wav"));

        current = other;
        chat.OnModelChanged();
        Assert.True(chat.AudioNotSupported);
        await chat.SendCommand.ExecuteAsync(null);
        Assert.Empty(other.Inputs);
        Assert.Contains("cannot listen to recordings", chat.Notice);
    }

    [Fact]
    public async Task TheLoadRequest_CarriesTheAudioTowerBesideAGguf()
    {
        using var services = new TestServices();
        using var dir = new TempDir();
        string gguf = dir.File("MiniCPM-o-4_5-Q4_K_M.gguf");
        string tower = dir.File(Path.Combine("audio", "MiniCPM-o-4_5-audio-F16.gguf"));
        await File.WriteAllBytesAsync(gguf, [0], TestContext.Current.CancellationToken);
        services.Runtime.Companions[gguf] = new Dictionary<string, string> { [AuxiliaryRoles.Audio] = tower };
        var entry = new LibraryEntry { Id = "minicpm-o", DisplayName = "MiniCPM-o", Path = gguf, Format = "GGUF", SizeBytes = 1 };

        var panel = new LoadOptionsViewModel(new LibraryEntryViewModel(entry), services.Services, _ => { }, () => { });
        await panel.WeightProbe.WaitAsync(TestContext.Current.CancellationToken);
        await panel.Estimate.WaitAsync(TestContext.Current.CancellationToken);

        Assert.True(panel.HasAudioTower);
        Assert.Equal(tower, panel.AudioTowerPath);
        Assert.Contains((AuxiliaryRoles.Audio, tower), panel.ToRequest().Auxiliary!);
        Assert.Equal(tower, EngineModelRuntime.ChatAuxiliary(panel.ToRequest())[AuxiliaryRoles.Audio]);

        services.Runtime.Companions.Clear();
        var without = new LoadOptionsViewModel(new LibraryEntryViewModel(entry), services.Services, _ => { }, () => { });
        await without.Estimate.WaitAsync(TestContext.Current.CancellationToken);
        Assert.False(without.HasAudioTower);
        Assert.Null(without.ToRequest().Auxiliary);
    }

    [Fact]
    public void TheChatLoad_KeepsTheRequestsAuxiliaryFiles_BesideTheProjector()
    {
        var request = new ModelLoadRequest("m", "/models/m.gguf", new LoadSettings(), [], Projector: "/models/mmproj.gguf",
            Auxiliary: [(AuxiliaryRoles.Audio, "/models/audio/m-audio.gguf")]);
        var auxiliary = EngineModelRuntime.ChatAuxiliary(request);
        Assert.Equal("/models/mmproj.gguf", auxiliary[AuxiliaryRoles.Mmproj]);
        Assert.Equal("/models/audio/m-audio.gguf", auxiliary[AuxiliaryRoles.Audio]);
        Assert.Empty(EngineModelRuntime.ChatAuxiliary(new ModelLoadRequest("m", "/models/m.gguf", new LoadSettings(), [])));
    }

    [Fact]
    public void AudioCompanion_IsOnlyLookedForBesideTextGenerationGgufFiles()
    {
        using var dir = new TempDir();
        string gguf = dir.File("model.gguf");
        File.WriteAllBytes(gguf, [0]);
        var companions = new Dictionary<string, string> { [AuxiliaryRoles.Audio] = "tower.gguf" };
        Assert.Equal("tower.gguf", AudioCompanion.Find(_ => companions, gguf, Sharplight.Models.ModelKinds.TextGeneration));
        Assert.Null(AudioCompanion.Find(_ => companions, gguf, Sharplight.Models.ModelKinds.SpeechRecognition));
        Assert.Null(AudioCompanion.Find(_ => companions, dir.File("missing.gguf"), Sharplight.Models.ModelKinds.TextGeneration));
        Assert.Null(AudioCompanion.Find(_ => companions, dir.File("model.slm"), Sharplight.Models.ModelKinds.TextGeneration));
        Assert.Equal([("vocoder", "v"), (AuxiliaryRoles.Audio, "t")], AudioCompanion.Add([("vocoder", "v")], "t"));
        Assert.Equal([(AuxiliaryRoles.Audio, "mine")], AudioCompanion.Add([(AuxiliaryRoles.Audio, "mine")], "t"));
        Assert.Null(AudioCompanion.Add(null, null));
    }

    [Fact]
    public async Task TheLibrary_GivesAGgufWithAnAudioTowerTheAudioCapability()
    {
        using var services = new TestServices();
        using var dir = new TempDir();
        string gguf = dir.File("model.gguf");
        string plain = dir.File("plain.gguf");
        await File.WriteAllBytesAsync(gguf, [0], TestContext.Current.CancellationToken);
        await File.WriteAllBytesAsync(plain, [0], TestContext.Current.CancellationToken);
        services.Settings.Update(settings => settings with { LocalModels = [gguf, plain] });
        var library = new ModelLibrary(services.Settings, null!,
            path => path == gguf ? new Dictionary<string, string> { [AuxiliaryRoles.Audio] = "tower.gguf" } : new Dictionary<string, string>());

        var entries = await library.ListAsync(TestContext.Current.CancellationToken);
        Assert.True(entries.Single(entry => entry.Path == gguf).Capabilities.HasFlag(ModelCapabilities.AudioInput));
        Assert.False(entries.Single(entry => entry.Path == plain).Capabilities.HasFlag(ModelCapabilities.AudioInput));
        Assert.True(new CapabilityBadges(ModelCapabilities.Chat | ModelCapabilities.AudioInput).Audio);
        Assert.False(new CapabilityBadges(ModelCapabilities.Chat | ModelCapabilities.AudioInput).TextOnly);
    }

    [Fact]
    public void AStandaloneAudioTowerGguf_IsJudgedAProjector_NotAModel()
    {
        var tower = new Dictionary<string, object> { ["general.architecture"] = "whisper", ["audio_pool_step"] = 5u };
        var verdict = CompatibilityChecker.FromInspection(Sharplight.Import.Gguf.GgufInspector.FromHeader(tower, null, null));
        Assert.Equal(CompatibilityState.Projector, verdict.State);
        Assert.Contains("audio tower", verdict.Reason);

        var whisper = new Dictionary<string, object> { ["general.architecture"] = "whisper" };
        Assert.NotEqual(CompatibilityState.Projector, CompatibilityChecker.FromInspection(Sharplight.Import.Gguf.GgufInspector.FromHeader(whisper, null, null)).State);
    }
}
