using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text;
using System.Threading.Channels;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Speech;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services;
using Sharplight.Studio.Services.Audio;
using Sharplight.Studio.Services.Pages;
using Sharplight.Studio.Services.Platform;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.ViewModels.Audio;
using Sharplight.Studio.ViewModels.Inference;
using Sharplight.Studio.ViewModels.Inference.Parameters;

namespace Sharplight.Studio.ViewModels.Speech;

/// <summary>
/// The Converse page (kind <c>speech-to-speech</c>): a spoken conversation with the chosen model's <see cref="ISpeechConversation"/> (Moshi). <b>Live</b> streams the
/// microphone into <see cref="ISpeechConversation.RespondStreamingAsync"/> and plays the model's audio as it arrives, with its text as a running transcript; <i>Stop talking</i>
/// ends the input and the model listens to <see cref="SpeechConversationOptions.ListenAfter"/> of silence for its reply. <b>Recording</b> sends a chosen or recorded clip
/// to <see cref="ISpeechConversation.RespondAsync"/>. The page tells when the device cannot keep up with real time (the updates arrive later than the audio they hold).
/// Chat models that hear recordings and speak in their own voice (<see cref="ModelCapabilities.SpeechConversation"/>: Qwen2.5-Omni, #1193) are offered too: their
/// conversation is turn-based (the reply starts when the user's audio ends, its times count from there), so live mode answers after <i>Stop talking</i>, measures
/// the lag from the reply's first audio, and the page offers the model's voices (<see cref="SpeechConversationOptions.Voice"/>).
/// </summary>
internal sealed partial class ConversePageViewModel : InferencePageViewModel
{
    /// <summary>The model's audio of a run (the gallery's file).</summary>
    public const string ReplyName = "reply.wav";

    /// <summary>The user's audio of a run.</summary>
    public const string InputName = "input.wav";

    /// <summary>The model's text of a run, one line per piece with its time.</summary>
    public const string TranscriptName = "transcript.txt";

    /// <summary>The voice item that asks for the model's default voice.</summary>
    public const string DefaultVoice = "Model's default";

    /// <summary>How far the reply may run behind the conversation before the page says the device cannot keep up (beyond one update's own latency).</summary>
    public static readonly TimeSpan LagTolerance = TimeSpan.FromSeconds(1);

    private static readonly FileFilter s_audioFiles = new("Audio files", ["*.wav", "*.flac", "*.mp3", "*.ogg", "*.oga", "*.opus"]);
    private static readonly FileFilter s_allFiles = new("All files", ["*"]);

    private AudioBuffer? _audio;
    private IRecording? _recording;
    private IAudioStream? _liveStream;
    private CancellationTokenSource? _playback;
    private string? _replyPath;
    private string _transcriptLines = "";
    private volatile bool _inputEnded;
    private bool _turnBased;
    private ILoadedModel? _voicesOf;
    private int _voiceRefresh;

    /// <param name="services">The services.</param>
    /// <param name="navigator">Moves to the library and Discover.</param>
    public ConversePageViewModel(StudioServices services, INavigator navigator)
        : base(services, navigator, ModelKinds.SpeechToSpeech, "converse", CreateParameters(services))
    {
        InputPlayer = new AudioPlayerViewModel(services);
        Player = new AudioPlayerViewModel(services);
        var modelSampling = Panel.Parameters.OfType<BoolParameterViewModel>().First(parameter => parameter.Key == "modelsampling");
        modelSampling.PropertyChanged += (_, _) => SyncSamplingVisibility();
        SyncSamplingVisibility();
    }

    /// <inheritdoc/>
    public override string Title => "Converse";

    /// <inheritdoc/>
    public override string Icon => "IconMic";

    /// <inheritdoc/>
    public override string KindNoun => "speech to speech";

    /// <summary>The typed parameter panel (maps to <see cref="SpeechConversationOptions"/>).</summary>
    public ParameterPanelViewModel<SpeechConversationOptions> Panel => (ParameterPanelViewModel<SpeechConversationOptions>)Parameters;

    /// <summary>
    /// The chosen model is a chat model that holds a turn-based conversation (<see cref="ModelCapabilities.SpeechConversation"/>: Qwen2.5-Omni): it answers after the
    /// user's audio ends, speaks in one of its voices (<see cref="Voices"/>), and the listen and chunk settings do not apply.
    /// </summary>
    public bool IsTurnBased => SelectedModel?.Capabilities.HasFlag(ModelCapabilities.SpeechConversation) == true;

    /// <summary>The voices of a turn-based model (<see cref="DefaultVoice"/> first, then the model's once it is loaded).</summary>
    public System.Collections.ObjectModel.ObservableCollection<string> Voices { get; } = [DefaultVoice];

    /// <summary>The voice the model answers in (<see cref="DefaultVoice"/>: its own default).</summary>
    [ObservableProperty]
    public partial string SelectedVoice { get; set; } = DefaultVoice;

    /// <summary>The player of the chosen or recorded clip (Recording mode).</summary>
    public AudioPlayerViewModel InputPlayer { get; }

    /// <summary>The player of the model's reply.</summary>
    public AudioPlayerViewModel Player { get; }

    /// <summary>Live mode (the microphone, streamed) is chosen; otherwise Recording mode (a clip, answered whole).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsRecordingMode), nameof(RunHint))]
    public partial bool IsLiveMode { get; set; } = true;

    /// <summary>Recording mode is chosen.</summary>
    public bool IsRecordingMode
    {
        get => !IsLiveMode;
        set => IsLiveMode = !value;
    }

    partial void OnIsLiveModeChanged(bool value) => OnInputChanged();

    /// <summary>A live conversation is running (from the model's load until the model has listened after the user).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsTalking))]
    public partial bool IsLive { get; private set; }

    /// <summary>The microphone of a live conversation is open (the user can still talk).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsTalking))]
    public partial bool IsMicrophoneOpen { get; private set; }

    /// <summary>The user is talking to the model now (the Stop talking button).</summary>
    public bool IsTalking => IsLive && IsMicrophoneOpen;

    /// <summary>Where the live conversation stands (listening, how much audio, how far the reply is behind).</summary>
    [ObservableProperty]
    public partial string LiveStatus { get; private set; } = "";

    /// <summary>Why the device cannot keep up with the conversation, or empty while it does.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsFallingBehind))]
    public partial string LagWarning { get; private set; } = "";

    /// <summary>The device fell behind real time in the current or last conversation.</summary>
    public bool IsFallingBehind => LagWarning.Length > 0;

    /// <summary>The model's audio of the live conversation is being played.</summary>
    [ObservableProperty]
    public partial bool IsPlaying { get; private set; }

    /// <summary>The clip file shown as the input (Recording mode).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(AudioName))]
    public partial string AudioPath { get; set; } = "";

    /// <summary>The name of the clip file.</summary>
    public string AudioName => Path.GetFileName(AudioPath);

    /// <summary>Length, rate and channels of the clip, or why it cannot be read.</summary>
    [ObservableProperty]
    public partial string AudioSummary { get; set; } = "";

    /// <summary>The microphone is recording a clip (Recording mode).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(RecordText))]
    public partial bool IsRecording { get; set; }

    /// <summary>A clip is chosen or recorded.</summary>
    public bool HasAudio => _audio is not null;

    /// <summary>The page is running a conversation or a reply (queued or running).</summary>
    public bool IsBusy => Queue.IsBusy;

    /// <summary>The text the model said so far (the running transcript).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasText))]
    [NotifyCanExecuteChangedFor(nameof(CopyCommand))]
    public partial string TranscriptText { get; private set; } = "";

    /// <summary>The model said something.</summary>
    public bool HasText => TranscriptText.Length > 0;

    /// <summary>There is a reply to play and save.</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(SaveCommand), nameof(OpenResultCommand))]
    public partial bool HasResult { get; private set; }

    /// <summary>Time, audio length and speed of the last run.</summary>
    [ObservableProperty]
    public partial string ResultSummary { get; private set; } = "";

    /// <summary>The microphone can be recorded on this machine.</summary>
    public bool CanRecord => Services.Recorder.IsAvailable;

    /// <summary>What records the microphone, or why it cannot.</summary>
    public string RecordHint => Services.Recorder.Description;

    /// <summary>Audio can be played on this machine.</summary>
    public bool CanPlay => Services.Player.IsAvailable;

    /// <summary>What plays the audio, or why it cannot.</summary>
    public string PlayHint => Services.Player.Description;

    /// <summary>The text of the clip's record button.</summary>
    public string RecordText => IsRecording ? "Stop recording" : "Record";

    /// <summary>Why the run button cannot run, for the hint next to it; empty when it can.</summary>
    public string RunHint => !HasModel ? "Load a speech-to-speech model (or a chat model that hears and speaks, such as Qwen2.5-Omni) first."
        : IsLiveMode && !CanRecord ? RecordHint
        : !IsLiveMode && !HasAudio ? "Choose or record a clip first."
        : "";

    /// <summary>
    /// Takes <paramref name="path"/> as the clip (Recording mode): decodes the file (WAV, FLAC, MP3, Ogg Vorbis or Ogg Opus) and shows its length.
    /// Unreadable or unsupported files are refused with a notice.
    /// </summary>
    /// <param name="path">The audio file.</param>
    /// <returns>Whether the file is usable.</returns>
    public async Task<bool> SetAudioAsync(string path)
    {
        Notice = "";
        if (!File.Exists(path))
        {
            Notice = $"{path} does not exist.";
            return false;
        }

        try
        {
            var audio = await Task.Run(() => Services.Decoder.Decode(path));
            _audio = audio;
            AudioPath = path;
            IsLiveMode = false;
            InputPlayer.Load(audio, path);
            AudioSummary = $"{AudioFormat.Length(audio.Duration)} · {audio.SampleRate / 1000.0:0.#} kHz · {(audio.Channels == 1 ? "mono" : audio.Channels + " channels")}";
            OnInputChanged();
            return true;
        }
        catch (Exception error) when (error is IOException or InvalidDataException or NotSupportedException or UnauthorizedAccessException or PlatformNotSupportedException)
        {
            Notice = $"{Path.GetFileName(path)} cannot be read: {error.Message}";
            return false;
        }
    }

    /// <summary>
    /// Whether a conversation fell behind real time: the update holding audio up to <paramref name="audioEnd"/> (conversation time) arrived at
    /// <paramref name="arrival"/> (wall time since the conversation started), later than the audio itself plus one update's latency and <see cref="LagTolerance"/>.
    /// </summary>
    /// <param name="arrival">When the update arrived, from the start of the conversation.</param>
    /// <param name="audioEnd">The end of the update's audio on the conversation's timeline.</param>
    /// <param name="chunk">The audio of one update (the latency the chunking adds).</param>
    /// <param name="lag">How far the update is behind the conversation.</param>
    public static bool IsBehind(TimeSpan arrival, TimeSpan audioEnd, TimeSpan chunk, out TimeSpan lag)
    {
        lag = arrival - audioEnd;
        return lag > chunk + LagTolerance;
    }

    /// <inheritdoc/>
    protected override void OnModelChanged(ILoadedModel? model)
    {
        OnPropertyChanged(nameof(IsTurnBased));
        bool turnBased = IsTurnBased;
        Panel.SetVisible("listen", !turnBased);
        Panel.SetVisible("chunk", !turnBased);
        if (!ReferenceEquals(model, _voicesOf))
        {
            _voicesOf = null;
            _voiceRefresh++;
            string chosen = SelectedVoice;
            Voices.Clear();
            Voices.Add(DefaultVoice);
            SelectedVoice = DefaultVoice;
            if (turnBased && model!.State is ResidentState.Ready or ResidentState.Busy)
            {
                _ = RefreshVoicesAsync(model, chosen);
            }
        }

        OnInputChanged();
    }

    /// <inheritdoc/>
    protected override void OnModelStateChanged(ILoadedModel model)
    {
        // A turn-based model's voices are listed once it is loaded (listing a sleeping model's voices would load it and its speech models).
        if (IsTurnBased && _voicesOf is null && model.State is ResidentState.Ready)
        {
            _ = RefreshVoicesAsync(model, SelectedVoice);
        }
    }

    /// <summary>Lists the voices of a turn-based model, keeping <paramref name="chosen"/> when the model has it.</summary>
    private async Task RefreshVoicesAsync(ILoadedModel model, string chosen)
    {
        _voicesOf = model;
        int refresh = ++_voiceRefresh;
        try
        {
            var own = await model.GetOwnVoicesAsync(CancellationToken.None);
            Services.Dispatcher.Post(() =>
            {
                if (refresh != _voiceRefresh)
                {
                    return;
                }

                Voices.Clear();
                Voices.Add(DefaultVoice);
                foreach (string voice in own.Voices)
                {
                    Voices.Add(voice);
                }

                SelectedVoice = Voices.FirstOrDefault(voice => string.Equals(voice, chosen, StringComparison.OrdinalIgnoreCase)) ?? DefaultVoice;
            });
        }
        catch (Exception error) when (error is NotSupportedException or InvalidOperationException or IOException or OperationCanceledException)
        {
            // The voices stay at the default; the model reports a problem when it speaks.
            if (refresh == _voiceRefresh)
            {
                _voicesOf = null;
            }
        }
    }

    /// <inheritdoc/>
    protected override void OnBusyChanged()
    {
        OnPropertyChanged(nameof(IsBusy));
        RunCommand.NotifyCanExecuteChanged();
    }

    /// <inheritdoc/>
    protected override void Restore(RunRecord record)
    {
        Panel.Apply(record.Options);
        if (record.Options.TryGetValue("voice", out var voice))
        {
            if (!Voices.Contains(voice))
            {
                Voices.Add(voice);
            }

            SelectedVoice = voice;
        }

        StopPlayback();
        string transcript = Archive.PathOf(record, TranscriptName);
        TranscriptText = record.Preview ?? "";
        _transcriptLines = File.Exists(transcript) ? File.ReadAllText(transcript) : "";
        LagWarning = record.Metadata.TryGetValue("behind", out var behind) ? $"The device fell {behind} behind this conversation." : "";
        string path = Archive.PathOf(record, ReplyName);
        if (File.Exists(path))
        {
            ShowResult(path, Summary(record.Metadata));
        }
        else
        {
            Notice = "The stored reply is gone.";
        }
    }

    private void SyncSamplingVisibility()
    {
        bool own = !Panel.GetBool("modelsampling");
        foreach (string key in (string[])["audiotemp", "audiotopk", "texttemp", "texttopk"])
        {
            Panel.SetVisible(key, own);
        }
    }

    private void OnInputChanged()
    {
        OnPropertyChanged(nameof(HasAudio));
        OnPropertyChanged(nameof(RunHint));
        RunCommand.NotifyCanExecuteChanged();
    }

    private bool CanRun() => HasModel && !IsBusy && !IsRecording && (IsLiveMode ? CanRecord : HasAudio);

    /// <summary>Opens the file picker for the clip.</summary>
    [RelayCommand]
    private async Task ChooseFileAsync()
    {
        var files = await Services.Platform.PickFilesAsync("Choose audio", [s_audioFiles, s_allFiles], allowMultiple: false);
        if (files.Count > 0)
        {
            await SetAudioAsync(files[0]);
        }
    }

    /// <summary>Starts recording a clip from the microphone, or stops and takes the recording as the clip.</summary>
    [RelayCommand]
    private async Task ToggleRecordingAsync()
    {
        if (_recording is { } running)
        {
            await running.StopAsync();
            running.Dispose();
            _recording = null;
            IsRecording = false;
            RunCommand.NotifyCanExecuteChanged();
            await SetAudioAsync(RecordingPath);
            return;
        }

        if (!Services.Recorder.IsAvailable)
        {
            Notice = Services.Recorder.Description;
            return;
        }

        Notice = "";
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(RecordingPath)!);
            InputPlayer.Stop();
            _recording = Services.Recorder.Start(RecordingPath);
            IsRecording = true;
            RunCommand.NotifyCanExecuteChanged();
        }
        catch (Exception error) when (error is IOException or InvalidOperationException or System.ComponentModel.Win32Exception or NotSupportedException)
        {
            Notice = $"The microphone could not be recorded: {error.Message}";
        }
    }

    private string RecordingPath => Path.Combine(Services.Pages.DirectoryFor("converse"), "recordings", "recording.wav");

    /// <summary>Live: starts a conversation over the microphone. Recording: answers the clip.</summary>
    [RelayCommand(CanExecute = nameof(CanRun))]
    private void Run()
    {
        var model = SelectedModel!;
        var options = Panel.Options;
        var values = Panel.Snapshot();
        _turnBased = IsTurnBased;
        if (_turnBased)
        {
            // The picker may clear its choice while its list is rebuilt: no choice is the default voice.
            string? voice = SelectedVoice is { Length: > 0 } chosen && chosen != DefaultVoice ? chosen : null;
            options = options with { Voice = voice };
            if (voice is not null)
            {
                values["voice"] = voice;
            }
        }

        Panel.Persist();
        Notice = "";
        LagWarning = "";
        LiveStatus = "";
        StopPlayback();
        Player.Clear();
        InputPlayer.Stop();
        HasResult = false;
        ResultSummary = "";
        TranscriptText = "";
        _transcriptLines = "";
        if (IsLiveMode)
        {
            IsLive = true;
            _inputEnded = false;
            LiveStatus = "Loading the model…";
            Queue.Enqueue("Live conversation", model.Id, context => ConverseLiveAsync(model, options, values, context));
        }
        else
        {
            var audio = _audio!;
            string name = Path.GetFileName(AudioPath);
            bool turnBased = _turnBased;
            Queue.Enqueue(name, model.Id, context => RespondAsync(model, audio, options, values, name, turnBased, context));
        }

        OnPropertyChanged(nameof(IsBusy));
        RunCommand.NotifyCanExecuteChanged();
    }

    /// <summary>Ends the user's side of the live conversation: the microphone closes and the model listens to <see cref="SpeechConversationOptions.ListenAfter"/> of silence.</summary>
    [RelayCommand]
    private void StopTalking()
    {
        _inputEnded = true;
        _liveStream?.Stop();
        IsMicrophoneOpen = false;
        if (_turnBased && IsLive)
        {
            LiveStatus = "The model is answering…";
        }
    }

    private async Task ConverseLiveAsync(ILoadedModel model, SpeechConversationOptions options, Dictionary<string, string> values, RunContext context)
    {
        var watch = new Stopwatch();
        RunOutcome outcome = RunOutcome.Completed;
        string? error = null;
        var reply = new List<float>();
        var heard = new List<float>();
        var words = new List<SpeechConversationText>();
        int sampleRate = 24000;
        int heardRate = 24000;
        TimeSpan worstLag = TimeSpan.Zero;
        TimeSpan firstReply = TimeSpan.Zero;
        TimeSpan inputEnd = TimeSpan.Zero;
        // A turn-based reply (its first update starts after the user's audio, once the input ended) is measured from its first audio's arrival: the wait for the
        // answer is "answer after", not lag.
        TimeSpan? replyOffset = null;
        bool behind = false;
        Task playing = Task.CompletedTask;
        var playback = Channel.CreateUnbounded<AudioBuffer>();
        try
        {
            context.Report(null, "Loading the model");
            using var lease = await model.AcquireClientAsync<ISpeechConversation>(context.CancellationToken).ConfigureAwait(false);
            var client = lease.Client;
            sampleRate = client.SampleRate;
            heardRate = client.SampleRate;
            var chunk = TimeSpan.FromSeconds(Math.Max(1, options.ChunkFrames) * client.FrameSamples / (double)client.SampleRate);
            using var stream = Services.Recorder.StartStream(client.SampleRate);
            _liveStream = stream;
            if (_inputEnded)
            {
                // Stopped while the model was loading.
                stream.Stop();
            }

            watch.Start();
            string listening = _turnBased ? "Listening — talk, then press Stop talking for the model's answer." : "Listening — talk to the model.";
            Services.Dispatcher.Post(() =>
            {
                IsMicrophoneOpen = true;
                LiveStatus = listening;
            });
            playing = StartStreamPlayback(playback.Reader);
            context.Report(null, "Listening");
            try
            {
                var input = Tee(stream.Buffers, heard, rate => heardRate = rate, () => inputEnd = watch.Elapsed, context.CancellationToken);
                await foreach (var update in client.RespondStreamingAsync(input, options, context.CancellationToken).ConfigureAwait(false))
                {
                    var arrival = watch.Elapsed;
                    var audioEnd = update.Time + update.Audio.Duration;
                    if (reply.Count == 0 && words.Count == 0)
                    {
                        firstReply = arrival;
                        if (_inputEnded && update.Time > TimeSpan.Zero)
                        {
                            replyOffset = arrival - update.Time;
                        }
                    }

                    using (var mono = update.Audio.ConvertTo(sampleRate, 1))
                    {
                        reply.AddRange(mono.Samples.Span);
                    }

                    words.AddRange(update.Words);

                    // The player disposes the chunk once played; a closed channel (playback stopped) leaves it to us.
                    if (!playback.Writer.TryWrite(update.Audio))
                    {
                        update.Audio.Dispose();
                    }

                    bool late = IsBehind(arrival - (replyOffset ?? TimeSpan.Zero), audioEnd, chunk > update.Audio.Duration ? chunk : update.Audio.Duration, out var lag);
                    if (lag > worstLag)
                    {
                        worstLag = lag;
                    }

                    behind |= late;
                    string text = Text(words);
                    double talked = stream.CapturedSeconds;
                    string status = !_inputEnded
                        ? $"Listening · you {talked:0.0} s · reply {audioEnd.TotalSeconds:0.0} s · {Math.Max(0, lag.TotalSeconds):0.0} s behind"
                        : $"The model is finishing its reply · {audioEnd.TotalSeconds:0.0} s";
                    string warning = behind ? LagText(worstLag) : "";
                    Services.Dispatcher.Post(() =>
                    {
                        TranscriptText = text;
                        LiveStatus = status;
                        LagWarning = warning;
                    });
                    context.Report(null, $"{audioEnd.TotalSeconds:0.0} s of conversation");
                }
            }
            finally
            {
                playback.Writer.TryComplete();
                _liveStream = null;
            }
        }
        catch (OperationCanceledException)
        {
            outcome = RunOutcome.Cancelled;
        }
        catch (Exception failure) when (failure is not OutOfMemoryException)
        {
            outcome = RunOutcome.Failed;
            error = failure.GetBaseException().Message;
        }
        finally
        {
            playback.Writer.TryComplete();
        }

        double seconds = watch.Elapsed.TotalSeconds;
        var metadata = new Dictionary<string, string>
        {
            ["mode"] = "live",
            ["you"] = AudioFormat.Length(TimeSpan.FromSeconds(heard.Count / (double)heardRate)),
            ["conversation"] = AudioFormat.Length(TimeSpan.FromSeconds(reply.Count / (double)sampleRate)),
        };
        if (replyOffset is not null)
        {
            // Turn-based: how long the model took to answer after the user stopped.
            metadata["answer after"] = $"{(firstReply - inputEnd).TotalSeconds:0.00} s";
        }
        else
        {
            metadata["first reply"] = $"{firstReply.TotalSeconds:0.00} s";
        }

        if (behind)
        {
            metadata["behind"] = $"{worstLag.TotalSeconds:0.0} s";
        }

        await FinishAsync(model, outcome, error, "Live conversation", values, metadata, seconds, new Dictionary<string, string> { ["mode"] = "live" },
            new AudioBuffer(reply.ToArray(), sampleRate), new AudioBuffer(heard.ToArray(), heardRate), words, playing, context).ConfigureAwait(false);
    }

    private async Task RespondAsync(ILoadedModel model, AudioBuffer audio, SpeechConversationOptions options, Dictionary<string, string> values, string name, bool turnBased,
        RunContext context)
    {
        var watch = Stopwatch.StartNew();
        RunOutcome outcome = RunOutcome.Completed;
        string? error = null;
        SpeechConversationResult? result = null;
        try
        {
            context.Report(null, "Loading the model");
            using var lease = await model.AcquireClientAsync<ISpeechConversation>(context.CancellationToken).ConfigureAwait(false);
            context.Report(null, "Responding");
            watch.Restart();
            result = await lease.Client.RespondAsync(audio, options, context.CancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            outcome = RunOutcome.Cancelled;
        }
        catch (Exception failure) when (failure is not OutOfMemoryException)
        {
            outcome = RunOutcome.Failed;
            error = failure.GetBaseException().Message;
        }

        double seconds = watch.Elapsed.TotalSeconds;
        var metadata = new Dictionary<string, string>
        {
            ["mode"] = "recording",
            ["clip"] = AudioFormat.Length(audio.Duration),
        };
        if (result is not null && turnBased)
        {
            // Turn-based: the reply follows silence as long as the clip; keep the reply alone.
            int lead = Math.Min(result.Audio.Samples.Length, (int)Math.Round(audio.Duration.TotalSeconds * result.Audio.SampleRate));
            var whole = result;
            result = result with { Audio = new AudioBuffer(whole.Audio.Samples[lead..].ToArray(), whole.Audio.SampleRate) };
            whole.Dispose();
            metadata["reply"] = AudioFormat.Length(result.Audio.Duration);
            metadata["speed"] = $"{result.Audio.Duration.TotalSeconds / Math.Max(0.001, seconds):0.00}x real time";
        }
        else if (result is not null)
        {
            double conversation = result.Audio.Duration.TotalSeconds;
            metadata["conversation"] = AudioFormat.Length(result.Audio.Duration);
            metadata["speed"] = $"{conversation / Math.Max(0.001, seconds):0.00}x real time";
            if (conversation < seconds)
            {
                // Compute took longer than the audio lasts: a live conversation would fall behind on this device.
                metadata["behind"] = $"{seconds - conversation:0.0} s";
            }
        }

        try
        {
            await FinishAsync(model, outcome, error, name, values, metadata, seconds, new Dictionary<string, string> { ["mode"] = "recording", ["file"] = name },
                result?.Audio, audio, result?.Words ?? [], Task.CompletedTask, context).ConfigureAwait(false);
        }
        finally
        {
            result?.Dispose();
        }
    }

    private async Task FinishAsync(ILoadedModel model, RunOutcome outcome, string? error, string title, Dictionary<string, string> values, Dictionary<string, string> metadata,
        double seconds, Dictionary<string, string> input, AudioBuffer? reply, AudioBuffer? heard, IReadOnlyList<SpeechConversationText> words, Task playing, RunContext context)
    {
        metadata["time"] = $"{seconds:0.0} s";
        string text = Text(words);
        string lines = Lines(words);
        Dictionary<string, byte[]>? files = null;
        if (outcome == RunOutcome.Completed && reply is { Samples.Length: > 0 })
        {
            files = new Dictionary<string, byte[]>
            {
                [ReplyName] = Wav(reply),
                [TranscriptName] = Encoding.UTF8.GetBytes(lines),
            };
            if (heard is { Samples.Length: > 0 })
            {
                files[InputName] = Wav(heard);
            }
        }

        var record = new RunRecord
        {
            Id = PageArchive.NewId(),
            Title = title,
            Model = model.Id,
            Outcome = outcome,
            Seconds = seconds,
            Error = error,
            Input = input,
            Options = values,
            Metadata = metadata,
            Preview = text,
            Files = files is null ? [] : [.. files.Keys],
        };
        if (outcome != RunOutcome.Cancelled)
        {
            Archive.WriteFiles(record, files);
        }

        await playing.ConfigureAwait(false);
        Services.Dispatcher.Post(() =>
        {
            if (outcome != RunOutcome.Cancelled)
            {
                Archive.Add(record);
            }

            IsLive = false;
            IsMicrophoneOpen = false;
            LiveStatus = "";
            TranscriptText = text;
            _transcriptLines = lines;
            if (metadata.TryGetValue("behind", out var behind))
            {
                LagWarning = LagText(behind);
            }

            if (files is not null)
            {
                ShowResult(Archive.PathOf(record, ReplyName), Summary(metadata));
            }

            StopPlayback();
        });
        if (outcome == RunOutcome.Cancelled)
        {
            throw new OperationCanceledException(context.CancellationToken);
        }

        if (error is not null)
        {
            Services.Dispatcher.Post(() => Notice = error);
            throw new InvalidOperationException(error);
        }
    }

    private static string LagText(TimeSpan lag) => LagText($"{lag.TotalSeconds:0.0} s");

    private static string LagText(string lag)
        => $"This device cannot keep up with the conversation: the reply fell up to {lag} behind real time. Moshi needs a fast GPU (about 24 ms per 80 ms frame on an RTX PRO 4500); on the CPU it is far from real time. Recording mode answers a clip at any speed.";

    private static string Summary(IReadOnlyDictionary<string, string> metadata) => string.Join(" · ", metadata.Where(pair => pair.Key != "mode").Select(pair => $"{pair.Key}: {pair.Value}"));

    private byte[] Wav(AudioBuffer audio) => Services.Encoder.EncodeToArray(audio);

    /// <summary>The model's text as one string (the pieces carry their own spaces).</summary>
    private static string Text(IReadOnlyList<SpeechConversationText> words) => string.Concat(words.Select(word => word.Text)).Trim();

    /// <summary>The model's text, one line per piece with the time it was said.</summary>
    private static string Lines(IReadOnlyList<SpeechConversationText> words)
        => string.Concat(words.Select(word => string.Create(CultureInfo.InvariantCulture,
            $"{(int)word.Time.TotalMinutes:00}:{word.Time.Seconds:00}.{word.Time.Milliseconds / 100}\t{word.Text.Trim()}\n")));

    /// <summary>Passes the microphone's buffers on and keeps a copy of what the model heard.</summary>
    private static async IAsyncEnumerable<AudioBuffer> Tee(IAsyncEnumerable<AudioBuffer> buffers, List<float> heard, Action<int> rate, Action ended,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        await foreach (var buffer in buffers.WithCancellation(cancellationToken).ConfigureAwait(false))
        {
            Copy(buffer, heard, rate);
            yield return buffer;
        }

        ended();
    }

    private static void Copy(AudioBuffer buffer, List<float> heard, Action<int> rate)
    {
        using var mono = buffer.ToMono();
        rate(mono.SampleRate);
        heard.AddRange(mono.Samples.Span);
    }

    /// <summary>Plays the model's audio back to back on one output stream while it arrives, when the player exists.</summary>
    private Task StartStreamPlayback(ChannelReader<AudioBuffer> chunks)
    {
        if (!Services.Player.IsAvailable)
        {
            return Task.CompletedTask;
        }

        _playback = new CancellationTokenSource();
        var token = _playback.Token;
        Services.Dispatcher.Post(() =>
        {
            IsPlaying = true;
            Services.Player.Hub.Claim(this, StopPlayback);
        });
        return Task.Run(async () =>
        {
            try
            {
                await Services.Player.PlayStreamAsync(chunks.ReadAllAsync(token), token).ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                // Stopped by the user.
            }
            catch (Exception error) when (error is IOException or InvalidOperationException or NotSupportedException or System.ComponentModel.Win32Exception)
            {
                Services.Dispatcher.Post(() => Notice = $"The audio could not be played: {error.Message}");
            }
        }, CancellationToken.None);
    }

    private void StopPlayback()
    {
        _playback?.Cancel();
        _playback = null;
        IsPlaying = false;
        Services.Player.Hub.Release(this);
    }

    private void ShowResult(string path, string summary)
    {
        _replyPath = path;
        ResultSummary = summary;
        HasResult = true;
        _ = Player.LoadAsync(path);
    }

    private bool CanUseResult() => HasResult;

    private bool CanCopy() => HasText;

    /// <summary>Stops playing the model's live audio (the conversation goes on).</summary>
    [RelayCommand]
    private void StopLive() => StopPlayback();

    /// <summary>Copies the model's text (one line per piece with its time when the run kept them).</summary>
    [RelayCommand(CanExecute = nameof(CanCopy))]
    private Task CopyAsync() => Services.Platform.CopyTextAsync(TranscriptText);

    /// <summary>Saves the reply as a WAV file where the user chooses.</summary>
    [RelayCommand(CanExecute = nameof(CanUseResult))]
    private async Task SaveAsync()
    {
        if (_replyPath is { } path && File.Exists(path))
        {
            await Exporter.SaveAsync(Services.Platform, "Save the reply", "reply.wav", await File.ReadAllBytesAsync(path));
        }
    }

    /// <summary>Saves the model's text with the time of every piece.</summary>
    [RelayCommand(CanExecute = nameof(CanCopy))]
    private async Task SaveTextAsync()
        => await Exporter.SaveTextAsync(Services.Platform, "Save the text", "reply.txt", _transcriptLines.Length > 0 ? _transcriptLines : TranscriptText + "\n");

    /// <summary>Opens the reply in the system's audio program.</summary>
    [RelayCommand(CanExecute = nameof(CanUseResult))]
    private void OpenResult()
    {
        if (_replyPath is { } path)
        {
            Services.Platform.Open(path);
        }
    }

    /// <summary>Cancels the queued and running conversations and stops playback.</summary>
    [RelayCommand]
    private void Cancel()
    {
        Queue.CancelAll();
        _liveStream?.Stop();
        StopPlayback();
    }

    private static ParameterPanelViewModel<SpeechConversationOptions> CreateParameters(StudioServices services)
    {
        ParameterViewModel[] parameters =
        [
            new BoolParameterViewModel("modelsampling", "Model's own sampling", "Moshi's settings: audio at temperature 0.8 from the top 250 codes, text at 0.7 from the top 25. Turn off to set them here.", true),
            new NumberParameterViewModel("audiotemp", "Audio temperature", "Randomness of the voice; 0 is greedy (full-duplex models then tend to stay silent or repeat themselves).", 0, 1.5, 0.05, 0.8),
            new NumberParameterViewModel("audiotopk", "Audio top-k", "Sample from the k most likely audio codes (0 = all).", 0, 2048, 1, 250),
            new NumberParameterViewModel("texttemp", "Text temperature", "Randomness of the words the model says.", 0, 1.5, 0.05, 0.7),
            new NumberParameterViewModel("texttopk", "Text top-k", "Sample from the k most likely text tokens (0 = all).", 0, 1000, 1, 25),
            new TextParameterViewModel("seed", "Seed", "A whole number for a repeatable reply to the same clip; empty is random.", "Random"),
            new NumberParameterViewModel("listen", "Listen after (s)", "How long the model keeps listening to silence after you stop, for its reply.", 0, 30, 0.5, 5),
            new NumberParameterViewModel("chunk", "Frames per update", "Frames of 80 ms the model produces per update while live: fewer means less delay before you hear it and more decoder runs.", 1, 25, 1, 4),
        ];
        ParameterPreset[] presets =
        [
            new("Balanced", new() { ["modelsampling"] = "true", ["chunk"] = "4", ["listen"] = "5" }, BuiltIn: true),
            new("Low latency", new() { ["modelsampling"] = "true", ["chunk"] = "1", ["listen"] = "5" }, BuiltIn: true),
            new("Less overhead", new() { ["modelsampling"] = "true", ["chunk"] = "10", ["listen"] = "5" }, BuiltIn: true),
        ];
        return new ParameterPanelViewModel<SpeechConversationOptions>(services.Pages, "converse", parameters, panel =>
        {
            long? seed = long.TryParse(panel.GetText("seed").Trim(), out long value) ? value : null;
            bool own = !panel.GetBool("modelsampling");
            return new SpeechConversationOptions
            {
                // Left at the defaults (seed only), the model's own settings apply; set, they replace them whole (top-p 1: Moshi samples the top k only).
                AudioSampling = own
                    ? new SamplingOptions { Temperature = (float)panel.GetNumber("audiotemp"), TopK = panel.GetInt("audiotopk"), TopP = 1f, MinP = 0f, Seed = seed }
                    : new SamplingOptions { Seed = seed },
                TextSampling = own
                    ? new SamplingOptions { Temperature = (float)panel.GetNumber("texttemp"), TopK = panel.GetInt("texttopk"), TopP = 1f, MinP = 0f, Seed = seed }
                    : new SamplingOptions(),
                ListenAfter = TimeSpan.FromSeconds(panel.GetNumber("listen")),
                ChunkFrames = Math.Max(1, panel.GetInt("chunk")),
            };
        }, presets);
    }
}
