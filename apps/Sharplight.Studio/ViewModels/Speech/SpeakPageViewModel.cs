using System.Collections.ObjectModel;
using System.Diagnostics;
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
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.ViewModels.Audio;
using Sharplight.Studio.ViewModels.Inference;
using Sharplight.Studio.ViewModels.Inference.Parameters;

namespace Sharplight.Studio.ViewModels.Speech;

/// <summary>
/// The Speak page (kind <c>speech-synthesis</c>): text goes to the chosen model's <see cref="ISpeechSynthesizer"/> and the audio can
/// be played (through the system's player program), saved as WAV or opened in the system's audio program. With <c>Play while
/// generating</c> the segments the model streams are played as they arrive. Built from the shared inference blocks.
/// </summary>
internal sealed partial class SpeakPageViewModel : InferencePageViewModel
{
    private const string AudioName = "speech.wav";
    private CancellationTokenSource? _playback;
    private string? _resultPath;

    /// <summary>The chosen model whose voices were listed, or null.</summary>
    private ILoadedModel? _voicesReadFrom;

    /// <param name="services">The services.</param>
    /// <param name="navigator">Moves to the library and Discover.</param>
    public SpeakPageViewModel(StudioServices services, INavigator navigator)
        : base(services, navigator, ModelKinds.SpeechSynthesis, "speak", CreateParameters(services))
    {
        Player = new AudioPlayerViewModel(services);
        ApplyTraits(SpeechModelTraits.None, []);
    }

    /// <inheritdoc/>
    public override string Title => "Speak";

    /// <inheritdoc/>
    public override string Icon => "IconSpeaker";

    /// <inheritdoc/>
    public override string KindNoun => "text to speech";

    /// <summary>The typed parameter panel (maps to <see cref="SpeechSynthesisOptions"/>).</summary>
    public ParameterPanelViewModel<SpeechSynthesisOptions> Panel => (ParameterPanelViewModel<SpeechSynthesisOptions>)Parameters;

    /// <summary>The text to speak.</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(RunCommand))]
    [NotifyPropertyChangedFor(nameof(RunHint))]
    public partial string InputText { get; set; } = "";

    partial void OnInputTextChanged(string value) => SyncSpeakers();

    /// <summary>What the chosen model offers beyond text and a voice (a script with speakers, diffusion options, a language list, voice design).</summary>
    public SpeechModelTraits Traits { get; private set; } = SpeechModelTraits.None;

    /// <summary>The model speaks a script with several speakers (VibeVoice, CSM).</summary>
    public bool IsMultiSpeaker => Traits.MultiSpeaker;

    /// <summary>The model's text is a script (speaker labels or tags) that the hint under the text box explains.</summary>
    public bool HasScriptHint => Traits.MultiSpeaker || Traits.SpeakerTags;

    /// <summary>The script names speakers, so a voice can be chosen for each.</summary>
    public bool HasSpeakers => Traits.MultiSpeaker && Speakers.Count > 0;

    /// <summary>The speakers of the script, each with a voice choice.</summary>
    public ObservableCollection<SpeakerVoiceViewModel> Speakers { get; } = [];

    /// <summary>How the script is written, for the hint under the text box (empty for models without scripts).</summary>
    public string ScriptHint => Traits.SpeakerTags
        ? "Write the dialogue with the speaker tags [S1] and [S2] at the start of each turn, and non-verbal sounds in parentheses such as (laughs), (coughs) or (sighs). One voice recording with its transcript (written with the same tags) gives the voices of both speakers."
        : !Traits.MultiSpeaker ? "" : Traits.ScriptInOneRequest
        ? "Write the conversation as lines \"Speaker 1: ...\", \"Speaker 2: ...\"; the model speaks the whole script in one pass, each speaker with the voice chosen below."
        : "Write the conversation as lines \"Speaker 0: ...\", \"Speaker 1: ...\"; the speakers are the model's voices 0 and 1, and the turns are spoken one after the other.";

    /// <summary>Appends the next speaker's label to the text, for writing a script without typing the labels.</summary>
    [RelayCommand]
    private void AddTurn()
    {
        var labels = SpeechScript.Speakers(InputText);
        int next;
        if (Traits.ScriptInOneRequest)
        {
            next = labels.Select(label => int.TryParse(label, out int number) ? number : 0).DefaultIfEmpty(0).Max() + 1;
        }
        else
        {
            // CSM has two speakers: alternate between them.
            next = labels.Count == 0 || labels[^1] != "0" ? 0 : 1;
        }

        string separator = InputText.Length == 0 || InputText.EndsWith('\n') ? "" : "\n";
        InputText += $"{separator}Speaker {next}: ";
    }

    private void SyncSpeakers()
    {
        if (!Traits.MultiSpeaker)
        {
            if (Speakers.Count > 0)
            {
                Speakers.Clear();
                OnPropertyChanged(nameof(HasSpeakers));
            }

            return;
        }

        var labels = SpeechScript.Speakers(InputText);
        for (int i = Speakers.Count - 1; i >= 0; i--)
        {
            if (!labels.Contains(Speakers[i].Speaker))
            {
                Speakers.RemoveAt(i);
            }
        }

        foreach (string label in labels)
        {
            if (Speakers.All(existing => existing.Speaker != label))
            {
                var speaker = new SpeakerVoiceViewModel(label);
                speaker.SetChoices(_builtInVoices, _savedVoiceNames, Traits.ScriptInOneRequest);
                Speakers.Add(speaker);
            }
        }

        OnPropertyChanged(nameof(HasSpeakers));
    }

    private IReadOnlyList<string> _builtInVoices = [];
    private IReadOnlyList<string> _savedVoiceNames = [];

    private void ApplyTraits(SpeechModelTraits traits, IReadOnlyList<string> voices)
    {
        // A model with another default guidance or other guidance values than the one before resets the guidance to its own (the user's value stays while
        // the model does).
        bool newGuidance = traits.ShowsGuidance && (Traits is not { ShowsGuidance: true } previous || previous.DefaultGuidance != traits.DefaultGuidance
            || !previous.GuidanceScales.SequenceEqual(traits.GuidanceScales));
        Traits = traits;
        _builtInVoices = voices;
        Panel.SetVisible("diffsteps", traits.DiffusionOptions);
        Panel.SetVisible("guidance", traits.ShowsGuidance);
        Panel.SetVisible("language", traits.Languages.Count > 0);
        Panel.SetVisible("design", traits.VoiceDesign);
        Panel.SetVisible("instructions", !traits.VoiceDesign);
        if (newGuidance)
        {
            var guidance = Panel.Parameters.OfType<NumberParameterViewModel>().First(candidate => candidate.Key == "guidance");
            SetGuidanceRange(guidance, traits.GuidanceScales);
            guidance.Value = traits.GuidanceScales.Count == 0 || traits.GuidanceScales.Contains((float)traits.DefaultGuidance) ? traits.DefaultGuidance : traits.GuidanceScales[0];
        }

        var language = Panel.Parameters.OfType<ChoiceParameterViewModel>().First(candidate => candidate.Key == "language");
        language.SetChoices(traits.Languages.Count == 0
            ? [new ParameterChoice("", "Automatic")]
            : [new ParameterChoice("", "Automatic"), .. traits.Languages.Select(name => new ParameterChoice(name, name.Length == 0 ? name : char.ToUpperInvariant(name[0]) + name[1..]))]);
        foreach (var speaker in Speakers)
        {
            speaker.SetChoices(voices, _savedVoiceNames, traits.ScriptInOneRequest);
        }

        SyncSpeakers();
        OnPropertyChanged(nameof(Traits));
        OnPropertyChanged(nameof(IsMultiSpeaker));
        OnPropertyChanged(nameof(ScriptHint));
        OnPropertyChanged(nameof(HasScriptHint));
        OnPropertyChanged(nameof(HasSpeakers));
    }

    /// <summary>
    /// Limits the guidance slider to a model's distilled scales (their range, in their smallest spacing: Kyutai tts-1.6b-en_fr 1 to 4 in steps of 0.5), or opens it
    /// to any value from 1 (off) to <see cref="GuidanceMaximum"/> in steps of 0.1 when the model takes any value.
    /// </summary>
    private static void SetGuidanceRange(NumberParameterViewModel guidance, IReadOnlyList<float> scales)
    {
        if (scales.Count == 0)
        {
            guidance.SetRange(1, GuidanceMaximum, 0.1);
            return;
        }

        double step = scales.Count == 1 ? 0.1 : scales.Zip(scales.Skip(1), (a, b) => Math.Round(b - (double)a, 4)).Where(gap => gap > 0).DefaultIfEmpty(0.1).Min();
        guidance.SetRange(scales[0], Math.Max(scales[^1], scales[0]), step);
    }

    /// <summary>The highest guidance the slider offers for models that take any value.</summary>
    private const double GuidanceMaximum = 5;

    /// <summary>The page is synthesizing (a run is queued or running).</summary>
    public bool IsSynthesizing => Queue.IsBusy;

    /// <summary>Speech streamed while it is generated is playing.</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(StopLiveCommand))]
    public partial bool IsPlaying { get; set; }

    /// <summary>The player of the result.</summary>
    public AudioPlayerViewModel Player { get; }

    /// <summary>Length, rate and speed of the result, or empty while there is none.</summary>
    [ObservableProperty]
    public partial string ResultSummary { get; set; } = "";

    /// <summary>A result is ready to play and export.</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(SaveCommand), nameof(OpenResultCommand))]
    public partial bool HasResult { get; set; }

    /// <summary>Audio can be played inside the app (a player program was found).</summary>
    public bool CanPlay => Services.Player.IsAvailable;

    /// <summary>What plays the sound, or why nothing can.</summary>
    public string PlayHint => Services.Player.Description;

    /// <summary>Why <see cref="RunCommand"/> cannot run, for the hint under the button; empty when it can.</summary>
    public string RunHint => !HasModel ? "Load a text-to-speech model first." : InputText.Trim().Length == 0 ? "Type the text to speak." : "";

    /// <inheritdoc/>
    protected override void OnModelChanged(ILoadedModel? model)
    {
        OnPropertyChanged(nameof(RunHint));
        RunCommand.NotifyCanExecuteChanged();
        _voicesReadFrom = model is { State: ResidentState.Ready or ResidentState.Busy } ? model : null;
        _ = RefreshVoicesAsync(model);
        _ = RefreshSavedVoicesAsync(null);
        SaveVoiceCommand.NotifyCanExecuteChanged();
    }

    /// <inheritdoc/>
    /// <remarks>Lists the voices once the chosen model became resident (once per choice: listing leases the model).</remarks>
    protected override void OnModelStateChanged(ILoadedModel model)
    {
        if (model.State is ResidentState.Ready or ResidentState.Busy && !ReferenceEquals(_voicesReadFrom, model))
        {
            _voicesReadFrom = model;
            _ = RefreshVoicesAsync(model);
            _ = RefreshSavedVoicesAsync(null);
        }
    }

    /// <inheritdoc/>
    protected override void OnBusyChanged()
    {
        OnPropertyChanged(nameof(IsSynthesizing));
        RunCommand.NotifyCanExecuteChanged();
    }

    /// <inheritdoc/>
    protected override void Restore(RunRecord record)
    {
        string path = Archive.PathOf(record, AudioName);
        Panel.Apply(record.Options);
        if (record.Input.TryGetValue("text", out var text))
        {
            InputText = text;
        }

        if (File.Exists(path))
        {
            ShowResult(path, string.Join(" · ", record.Metadata.Select(pair => $"{pair.Key}: {pair.Value}")));
        }
        else
        {
            Notice = "The stored audio is gone.";
        }
    }

    /// <summary>The saved voices (the voice library in the storage layout's data folder).</summary>
    public VoiceLibrary VoiceLibrary => new(Services.StorageLocation.Current);

    /// <summary>The name a new saved voice gets.</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(SaveVoiceCommand))]
    public partial string VoiceName { get; set; } = "";

    /// <summary>A voice is being made from the reference recording.</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(SaveVoiceCommand))]
    public partial bool IsSavingVoice { get; set; }

    /// <summary>The microphone is recording the reference.</summary>
    [ObservableProperty]
    public partial bool IsRecordingReference { get; set; }

    /// <summary>The voice library has a voice for the chosen model.</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(DeleteVoiceCommand))]
    public partial bool HasSavedVoices { get; set; }

    /// <summary>The text of the record button.</summary>
    public string RecordReferenceText => IsRecordingReference ? "Stop recording" : "Record a reference";

    /// <summary>Audio can be recorded (a microphone was found).</summary>
    public bool CanRecord => Services.Recorder.IsAvailable;

    partial void OnIsRecordingReferenceChanged(bool value) => OnPropertyChanged(nameof(RecordReferenceText));

    private IRecording? _referenceRecording;

    private string ReferenceRecordingPath => Path.Combine(Services.Pages.DirectoryFor("speak"), "recordings", "reference.wav");

    private ChoiceParameterViewModel SavedVoiceParameter => Panel.Parameters.OfType<ChoiceParameterViewModel>().First(candidate => candidate.Key == "savedvoice");

    private bool CanSaveVoice() => HasModel && !IsSavingVoice && VoiceName.Trim().Length > 0;

    /// <summary>Makes a reusable voice from the reference recording (and its words) with the chosen model, and saves it in the voice library.</summary>
    [RelayCommand(CanExecute = nameof(CanSaveVoice))]
    private async Task SaveVoiceAsync()
    {
        var model = SelectedModel!;
        string name = VoiceName.Trim();
        string path = Panel.GetText("reference").Trim();
        string referenceText = Panel.GetText("referencetext").Trim();
        if (path.Length == 0 || !File.Exists(path))
        {
            Notice = "Set the reference recording first (a WAV file, or record one).";
            return;
        }

        Notice = "";
        IsSavingVoice = true;
        try
        {
            var recording = await Task.Run(() => Services.Decoder.Decode(path));
            using var lease = await model.AcquireClientAsync<ISpeechSynthesizer>(CancellationToken.None);
            if (lease.Client.GetService(typeof(IVoiceCloner)) is not IVoiceCloner cloner)
            {
                Notice = "This model cannot clone a voice.";
                return;
            }

            var voice = await cloner.CreateVoiceAsync(name, recording, referenceText.Length > 0 ? referenceText : null);
            await Task.Run(() => VoiceLibrary.Save(voice));
            VoiceName = "";
            await RefreshSavedVoicesAsync(name);
        }
        catch (Exception error) when (error is IOException or InvalidOperationException or NotSupportedException or ArgumentException or InvalidDataException)
        {
            Notice = $"The voice could not be saved: {error.Message}";
        }
        finally
        {
            IsSavingVoice = false;
        }
    }

    private bool CanDeleteVoice() => HasSavedVoices;

    /// <summary>Deletes the chosen saved voice.</summary>
    [RelayCommand(CanExecute = nameof(CanDeleteVoice))]
    private async Task DeleteVoiceAsync()
    {
        string name = SavedVoiceParameter.Value;
        if (name.Length == 0)
        {
            return;
        }

        await Task.Run(() => VoiceLibrary.Delete(name));
        await RefreshSavedVoicesAsync(null);
    }

    /// <summary>Starts recording the microphone as the reference, or stops and takes the recording as the reference file.</summary>
    [RelayCommand]
    private async Task ToggleReferenceRecordingAsync()
    {
        if (_referenceRecording is { } running)
        {
            await running.StopAsync();
            running.Dispose();
            _referenceRecording = null;
            IsRecordingReference = false;
            Panel.Parameters.OfType<TextParameterViewModel>().First(candidate => candidate.Key == "reference").Deserialize(ReferenceRecordingPath);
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
            Directory.CreateDirectory(Path.GetDirectoryName(ReferenceRecordingPath)!);
            _referenceRecording = Services.Recorder.Start(ReferenceRecordingPath);
            IsRecordingReference = true;
        }
        catch (Exception error) when (error is IOException or InvalidOperationException or System.ComponentModel.Win32Exception or NotSupportedException)
        {
            Notice = $"The microphone could not be recorded: {error.Message}";
        }
    }

    /// <summary>
    /// Lists the saved voices of the chosen model's family (none while no model is resident: the library also holds voices no synthesizer takes, such as MiniCPM-o 4.5's
    /// token2wav caches of ~350 MB, which <see cref="VoiceLibrary.Load"/> would read whole; #1205) and selects <paramref name="select"/> when given.
    /// </summary>
    /// <param name="select">The voice to choose, or <see langword="null"/> to keep the choice.</param>
    /// <returns>A task that completes when the choices are set.</returns>
    internal async Task RefreshSavedVoicesAsync(string? select)
    {
        string? architecture = null;
        if (SelectedModel is { State: ResidentState.Ready or ResidentState.Busy } model)
        {
            try
            {
                using var lease = await model.AcquireClientAsync<ISpeechSynthesizer>(CancellationToken.None);
                // The cloner the client offers decides (a Kyutai TTS model with voice embeddings implements the interface but offers none: it takes no saved voices).
                architecture = lease.Client.GetService(typeof(IVoiceCloner)) is IVoiceCloner cloner ? cloner.VoiceArchitecture : "";
            }
            catch (Exception error) when (error is NotSupportedException or InvalidOperationException)
            {
                architecture = null;
            }
        }

        var names = architecture is null or { Length: 0 } ? [] : await Task.Run(() => VoiceLibrary.List(architecture));
        var parameter = SavedVoiceParameter;
        parameter.SetChoices([new ParameterChoice("", "None"), .. names.Select(name => new ParameterChoice(name, name))]);
        if (select is not null)
        {
            parameter.Deserialize(select);
        }

        HasSavedVoices = names.Count > 0;
        Panel.SetVisible("savedvoice", names.Count > 0);
        _savedVoiceNames = names;
        foreach (var speaker in Speakers)
        {
            speaker.SetChoices(_builtInVoices, names, Traits.ScriptInOneRequest);
        }
    }

    /// <summary>Lists the voices of the model when it is resident (asking a sleeping model would load it), and hides the voice choice when it has none.</summary>
    /// <param name="model">The chosen model.</param>
    /// <returns>A task that completes when the voices are listed.</returns>
    internal async Task RefreshVoicesAsync(ILoadedModel? model)
    {
        IReadOnlyList<string> voices = [];
        var traits = SpeechModelTraits.None;
        if (model is { State: ResidentState.Ready or ResidentState.Busy })
        {
            try
            {
                using var lease = await model.AcquireClientAsync<ISpeechSynthesizer>(CancellationToken.None);
                voices = lease.Client.Voices;
                traits = SpeechModelTraits.For(lease.Client);
            }
            catch (Exception error) when (error is NotSupportedException or InvalidOperationException)
            {
                voices = [];
            }
        }

        ApplyTraits(traits, voices);
        // A multi-speaker model offers its voices in the script's speaker rows, not as one voice for the whole text.
        if (traits.MultiSpeaker)
        {
            voices = [];
        }

        var parameter = Panel.Parameters.OfType<ChoiceParameterViewModel>().First(candidate => candidate.Key == "voice");
        parameter.SetChoices([new ParameterChoice("", voices.Count == 0 ? "Model's own voice" : "Default voice"), .. voices.Select(voice => new ParameterChoice(voice, voice))]);
        Panel.SetVisible("voice", voices.Count > 0);
    }

    private bool CanRun() => HasModel && InputText.Trim().Length > 0;

    /// <summary>Speaks the text with the chosen model and the current parameters.</summary>
    [RelayCommand(CanExecute = nameof(CanRun))]
    private void Run()
    {
        var model = SelectedModel!;
        string text = InputText.Trim();
        var options = Panel.Options;
        bool stream = Panel.GetBool("stream");
        var values = Panel.Snapshot();
        Panel.Persist();
        Notice = "";
        StopPlayback();
        Player.Clear();
        HasResult = false;
        ResultSummary = "";
        var script = Traits.MultiSpeaker && Speakers.Count > 0 ? new ScriptPlan(Traits.ScriptInOneRequest, [.. Speakers.Select(speaker => new SpeakerPlan(speaker.Speaker, speaker.Selected.Value,
            speaker.ReferencePath.Trim(), speaker.ReferenceText.Trim()))]) : null;
        Queue.Enqueue(text.Length > 60 ? text[..60] + "…" : text, model.Id, context => SynthesizeAsync(model, text, options, stream, values, script, context));
        OnPropertyChanged(nameof(IsSynthesizing));
        RunCommand.NotifyCanExecuteChanged();
    }

    private async Task SynthesizeAsync(ILoadedModel model, string text, SpeechSynthesisOptions options, bool stream, Dictionary<string, string> values, ScriptPlan? script, RunContext context)
    {
        var watch = Stopwatch.StartNew();
        AudioBuffer? audio = null;
        SpeechSynthesisResult? whole = null;
        string? error = null;
        RunOutcome outcome = RunOutcome.Completed;
        string title = text.Length > 60 ? text[..60] + "…" : text;
        Task playing = Task.CompletedTask;
        double? firstAudio = null;
        try
        {
            context.Report(null, "Loading the model");
            using var lease = await model.AcquireClientAsync<ISpeechSynthesizer>(context.CancellationToken).ConfigureAwait(false);
            context.Report(null, "Speaking");
            if (script is { OneRequest: true })
            {
                options = options with { SpeakerVoices = await ResolveSpeakerVoicesAsync(lease.Client, script, context.CancellationToken).ConfigureAwait(false) };
            }

            if (script is { OneRequest: false })
            {
                audio = await SpeakTurnsAsync(lease.Client, text, options, script, context).ConfigureAwait(false);
            }
            else if (stream)
            {
                var samples = new List<float>();
                int segments = 0;
                var playback = Channel.CreateUnbounded<AudioBuffer>();
                playing = StartStreamPlayback(playback.Reader);
                try
                {
                    await foreach (var segment in lease.Client.SynthesizeStreamingAsync(text, options, context.CancellationToken).ConfigureAwait(false))
                    {
                        if (segments == 0)
                        {
                            firstAudio = watch.Elapsed.TotalSeconds;
                        }

                        samples.AddRange(segment.Samples.Span);
                        segments++;
                        context.Report(null, $"{segments} chunks, {samples.Count / (double)lease.Client.SampleRate:0.0} s of audio");
                        if (!playback.Writer.TryWrite(segment))
                        {
                            segment.Dispose();
                        }
                    }
                }
                finally
                {
                    playback.Writer.TryComplete();
                }

                audio = new AudioBuffer(samples.ToArray(), lease.Client.SampleRate);
            }
            else
            {
                whole = await lease.Client.SynthesizeAsync(text, options, context.CancellationToken).ConfigureAwait(false);
                audio = whole.Audio;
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

        double seconds = watch.Elapsed.TotalSeconds;
        var metadata = new Dictionary<string, string> { ["time"] = $"{seconds:0.0} s" };
        if (firstAudio is { } first)
        {
            metadata["first audio"] = $"{first:0.00} s";
        }

        Dictionary<string, byte[]>? files = null;
        if (outcome == RunOutcome.Completed && audio is not null)
        {
            files = new Dictionary<string, byte[]> { [AudioName] = Services.Encoder.EncodeToArray(audio) };
            metadata["audio"] = AudioFormat.Length(audio.Duration);
            metadata["rate"] = $"{audio.SampleRate / 1000.0:0.#} kHz";
            metadata["speed"] = $"{seconds / Math.Max(0.001, audio.Duration.TotalSeconds):0.00}x real-time factor";
            if (options.Voice is { } voice)
            {
                metadata["voice"] = voice.ToString();
            }
        }

        whole?.Dispose();
        var record = new RunRecord
        {
            Id = PageArchive.NewId(),
            Title = title,
            Model = model.Id,
            Outcome = outcome,
            Seconds = seconds,
            Error = error,
            Input = new Dictionary<string, string> { ["text"] = text },
            Options = values,
            Metadata = metadata,
            Preview = text.Length > 240 ? text[..240] + "…" : text,
            Files = files is null ? [] : [AudioName],
        };
        if (outcome != RunOutcome.Cancelled)
        {
            Archive.WriteFiles(record, files);
            Services.Dispatcher.Post(() =>
            {
                Archive.Add(record);
                if (files is not null)
                {
                    ShowResult(Archive.PathOf(record, AudioName), string.Join(" · ", metadata.Select(pair => $"{pair.Key}: {pair.Value}")));
                }
            });
        }

        await playing.ConfigureAwait(false);
        Services.Dispatcher.Post(() =>
        {
            IsPlaying = false;
            Services.Player.Hub.Release(this);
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

    private sealed record SpeakerPlan(string Speaker, string Voice, string ReferencePath, string ReferenceText);

    private sealed record ScriptPlan(bool OneRequest, IReadOnlyList<SpeakerPlan> Speakers);

    /// <summary>Makes the voice of every speaker that has a saved voice or a reference recording (a model that speaks the script in one request takes them as a map).</summary>
    private async Task<IReadOnlyDictionary<string, SpeechVoice>?> ResolveSpeakerVoicesAsync(ISpeechSynthesizer client, ScriptPlan script, CancellationToken cancellationToken)
    {
        var voices = new Dictionary<string, SpeechVoice>(StringComparer.Ordinal);
        foreach (var speaker in script.Speakers)
        {
            if (speaker.Voice.StartsWith("saved:", StringComparison.Ordinal))
            {
                voices[speaker.Speaker] = SpeechVoice.FromProfile(await Task.Run(() => VoiceLibrary.Load(speaker.Voice["saved:".Length..]), cancellationToken).ConfigureAwait(false));
            }
            else if (speaker.Voice == SpeakerVoiceViewModel.ReferenceFile)
            {
                if (speaker.ReferencePath.Length == 0 || !File.Exists(speaker.ReferencePath))
                {
                    throw new InvalidOperationException($"Speaker {speaker.Speaker} has no reference recording: choose a WAV file.");
                }

                if (client.GetService(typeof(IVoiceCloner)) is not IVoiceCloner cloner)
                {
                    throw new NotSupportedException("This model cannot make a voice from a recording.");
                }

                var recording = await Task.Run(() => Services.Decoder.Decode(speaker.ReferencePath), cancellationToken).ConfigureAwait(false);
                voices[speaker.Speaker] = SpeechVoice.FromProfile(await cloner.CreateVoiceAsync($"speaker-{speaker.Speaker}", recording, speaker.ReferenceText.Length > 0 ? speaker.ReferenceText : null, cancellationToken).ConfigureAwait(false));
            }
        }

        return voices.Count == 0 ? null : voices;
    }

    /// <summary>Speaks a script turn by turn with the voice of each speaker (a model that has no script input: CSM) and joins the turns with a short pause.</summary>
    private static async Task<AudioBuffer> SpeakTurnsAsync(ISpeechSynthesizer client, string text, SpeechSynthesisOptions options, ScriptPlan script, RunContext context)
    {
        var turns = SpeechScript.Parse(text);
        var samples = new List<float>();
        for (int i = 0; i < turns.Count; i++)
        {
            context.CancellationToken.ThrowIfCancellationRequested();
            var turn = turns[i];
            var plan = script.Speakers.FirstOrDefault(speaker => speaker.Speaker == turn.Speaker);
            string? voice = plan is not null && plan.Voice.StartsWith("voice:", StringComparison.Ordinal) ? plan.Voice["voice:".Length..] : client.Voices.Contains(turn.Speaker) ? turn.Speaker : null;
            context.Report((double)i / turns.Count, $"Speaker {turn.Speaker}, turn {i + 1} of {turns.Count}");
            using var result = await client.SynthesizeAsync(turn.Text, options with { Voice = voice }, context.CancellationToken).ConfigureAwait(false);
            if (i > 0)
            {
                samples.AddRange(new float[client.SampleRate * 3 / 10]);
            }

            samples.AddRange(result.Audio.Samples.Span);
        }

        return new AudioBuffer(samples.ToArray(), client.SampleRate);
    }

    /// <summary>Plays the streamed chunks back to back on one output stream while they arrive, when the player exists.</summary>
    private Task StartStreamPlayback(ChannelReader<AudioBuffer> chunks)
    {
        if (!Services.Player.IsAvailable)
        {
            return Task.CompletedTask;
        }

        _playback ??= new CancellationTokenSource();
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

    private void ShowResult(string path, string summary)
    {
        _resultPath = path;
        ResultSummary = summary;
        HasResult = true;
        _ = Player.LoadAsync(path);
    }

    private bool CanUseResult() => HasResult;

    /// <summary>Stops the speech streamed while it is generated (the generation goes on).</summary>
    [RelayCommand(CanExecute = nameof(IsPlaying))]
    private void StopLive() => StopPlayback();

    private void StopPlayback()
    {
        _playback?.Cancel();
        _playback = null;
        IsPlaying = false;
        Services.Player.Hub.Release(this);
    }

    /// <summary>Saves the result as a WAV file where the user chooses.</summary>
    [RelayCommand(CanExecute = nameof(CanUseResult))]
    private async Task SaveAsync()
    {
        if (_resultPath is { } path && File.Exists(path))
        {
            await Exporter.SaveAsync(Services.Platform, "Save audio", "speech.wav", await File.ReadAllBytesAsync(path));
        }
    }

    /// <summary>Opens the result in the system's audio program.</summary>
    [RelayCommand(CanExecute = nameof(CanUseResult))]
    private void OpenResult()
    {
        if (_resultPath is { } path)
        {
            Services.Platform.Open(path);
        }
    }

    /// <summary>Cancels the queued and running syntheses and stops playback.</summary>
    [RelayCommand]
    private void Cancel()
    {
        Queue.CancelAll();
        StopPlayback();
    }

    private static ParameterPanelViewModel<SpeechSynthesisOptions> CreateParameters(StudioServices services)
    {
        ParameterViewModel[] parameters =
        [
            new ChoiceParameterViewModel("voice", "Voice", "The speakers the model offers.", [new("", "Model's own voice")]),
            new ChoiceParameterViewModel("savedvoice", "Saved voice", "A voice made from a recording and saved in the voice library (cloning models); it replaces the voice and the reference recording.", [new("", "None")]),
            new NumberParameterViewModel("speed", "Speed", "Speaking rate, for models that support it.", 0.5, 2, 0.05, 1),
            new NumberParameterViewModel("temperature", "Temperature", "0 is greedy: the same text always sounds the same.", 0, 1.5, 0.05, 0.4),
            new NumberParameterViewModel("topk", "Top-k", "Sample from the k most likely audio tokens (0 = all).", 0, 100, 1, 40),
            new NumberParameterViewModel("topp", "Top-p", "Sample from the smallest set of tokens with this probability.", 0.1, 1, 0.05, 0.9),
            new NumberParameterViewModel("repetition", "Repetition penalty", "Above 1 discourages repeating audio tokens.", 1, 1.5, 0.05, 1.1),
            new ChoiceParameterViewModel("language", "Language", "The language of the text, for models that take one (OmniVoice speaks more than 600).", [new("", "Automatic")]),
            new NumberParameterViewModel("diffsteps", "Diffusion steps", "Denoising steps per audio frame of models with a diffusion head (VibeVoice, VoxCPM2): more steps cost more time.", 1, 50, 1, 10),
            new NumberParameterViewModel("guidance", "Guidance", "Classifier-free guidance of models with a diffusion head (VibeVoice 1.3, VoxCPM2 2.0 by default) and of Kyutai TTS (2.0 by default; tts-1.6b-en_fr takes 1 to 4 in steps of 0.5); 1 turns it off.", 1, GuidanceMaximum, 0.1, 1.3),
            new TextParameterViewModel("seed", "Seed", "A whole number for repeatable output; empty is random.", "Random"),
            new TextParameterViewModel("reference", "Reference recording", "A WAV file of the voice to speak with (CosyVoice 3, F5-TTS, Chatterbox, XTTS, OmniVoice, VoxCPM2; Kyutai tts-0.75b-en-public continues it, up to 20 s).", "Path to a .wav file"),
            new TextParameterViewModel("referencetext", "Reference text", "The words spoken in the reference recording (CosyVoice 3 zero-shot, F5-TTS; OmniVoice needs them; VoxCPM2 then also continues the recording).", "Optional"),
            new TextParameterViewModel("design", "Voice design", "Describes the voice to make instead of cloning one, e.g. \"female, young adult, british accent\" (OmniVoice: a reference recording or a saved voice replaces it; VoxCPM2: with a reference recording it steers the style, e.g. \"slightly faster, cheerful tone\").", "e.g. female, low pitch, british accent"),
            new TextParameterViewModel("instructions", "Instructions", "How to speak, e.g. \"Please speak as fast as possible.\" (CosyVoice 3); the voice to design, e.g. \"female, british accent\" (OmniVoice).", "Optional"),
            new BoolParameterViewModel("stream", "Play while generating", "Speak chunk by chunk as the model generates them, for a short wait before the first sound (CosyVoice 3 and XTTS stream within a sentence, Chatterbox per clause)."),
        ];
        ParameterPreset[] presets =
        [
            new("Natural", new() { ["temperature"] = "0.4", ["topk"] = "40", ["topp"] = "0.9", ["repetition"] = "1.1" }, BuiltIn: true),
            new("Deterministic", new() { ["temperature"] = "0", ["topk"] = "1", ["topp"] = "1", ["repetition"] = "1" }, BuiltIn: true),
            new("Expressive", new() { ["temperature"] = "0.8", ["topk"] = "60", ["topp"] = "0.95", ["repetition"] = "1.1" }, BuiltIn: true),
        ];
        return new ParameterPanelViewModel<SpeechSynthesisOptions>(services.Pages, "speak", parameters, panel => new SpeechSynthesisOptions
        {
            // A saved voice wins over a reference recording, which wins over a named voice.
            Voice = panel.GetChoice("savedvoice") is { Length: > 0 } saved && new VoiceLibrary(services.StorageLocation.Current).Contains(saved)
                ? SpeechVoice.FromProfile(new VoiceLibrary(services.StorageLocation.Current).Load(saved))
                : panel.GetText("reference").Trim() is { Length: > 0 } reference && File.Exists(reference)
                    ? SpeechVoice.FromRecording(services.Decoder.Decode(reference), panel.GetText("referencetext").Trim() is { Length: > 0 } referenceText ? referenceText : null)
                    : panel.GetChoice("voice") is { Length: > 0 } voice ? SpeechVoice.Named(voice) : null,
            Speed = (float)panel.GetNumber("speed"),
            Instructions = (panel.Parameters.First(candidate => candidate.Key == "design").IsVisibleNow ? panel.GetText("design") : panel.GetText("instructions")).Trim() is { Length: > 0 } instructions ? instructions : null,
            Language = panel.GetChoice("language") is { Length: > 0 } language ? language : null,
            DiffusionSteps = panel.Parameters.First(candidate => candidate.Key == "diffsteps").IsVisibleNow ? panel.GetInt("diffsteps") : null,
            GuidanceScale = panel.Parameters.First(candidate => candidate.Key == "guidance").IsVisibleNow ? (float)panel.GetNumber("guidance") : null,
            Sampling = new SamplingOptions
            {
                Temperature = (float)panel.GetNumber("temperature"),
                TopK = panel.GetInt("topk"),
                TopP = (float)panel.GetNumber("topp"),
                RepetitionPenalty = (float)panel.GetNumber("repetition"),
                Seed = long.TryParse(panel.GetText("seed").Trim(), out long seed) ? seed : null,
            },
        }, presets);
    }
}
