using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Audio;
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
/// The Transcribe page (kind <c>speech-recognition</c>): audio from a WAV file or the microphone goes to the chosen model's
/// <see cref="ISpeechRecognizer"/>; the timestamped segments appear while the model decodes, and the transcript can be copied or
/// exported as text, SubRip or WebVTT. <b>Live</b> mode streams the microphone through <see cref="ISpeechRecognizer.TranscribeLiveAsync"/>: the confirmed text
/// grows as final updates arrive, the unconfirmed tail (partial updates) is shown after it, and stopping ends the input so the recognizer confirms the rest.
/// A model that cannot detect the language itself (<see cref="ISpeechRecognizer.RequiresLanguage"/>: Canary, Nemotron, Cohere Transcribe) gets an
/// <b>Automatic</b> language choice while a spoken-language identifier (kind <c>spoken-language-identification</c>) is resident: the run wraps the recognizer
/// with <see cref="SpeechRecognizerExtensions.WithLanguageIdentifier"/> and shows the identified language (#2880).
/// Built from the shared inference blocks (picker, parameters, queue, history, outputs).
/// </summary>
internal sealed partial class TranscribePageViewModel : InferencePageViewModel
{
    private const string TranscriptName = "transcript.json";

    private static readonly ParameterChoice[] s_languages =
    [
        new("", "Detect the language"), new("en", "English"), new("de", "German"), new("fr", "French"), new("es", "Spanish"),
        new("it", "Italian"), new("pt", "Portuguese"), new("nl", "Dutch"), new("pl", "Polish"), new("sv", "Swedish"),
        new("da", "Danish"), new("no", "Norwegian"), new("fi", "Finnish"), new("cs", "Czech"), new("ru", "Russian"),
        new("uk", "Ukrainian"), new("tr", "Turkish"), new("el", "Greek"), new("ar", "Arabic"), new("he", "Hebrew"),
        new("hi", "Hindi"), new("zh", "Chinese"), new("ja", "Japanese"), new("ko", "Korean"), new("vi", "Vietnamese"),
        new("th", "Thai"), new("id", "Indonesian"),
    ];

    /// <summary>The value of the language choice that lets a spoken-language identifier choose the language for a model that needs one.</summary>
    internal const string AutomaticLanguage = "auto";

    private static readonly ParameterChoice s_automatic = new(AutomaticLanguage, "Automatic");

    private const string LanguageHint = "Detected from the audio when not set.";
    private const string AutomaticLanguageHint = "Automatic: the language identifier picks the language from the start of the recording (live: after about 1 s of speech).";
    private const string RequiredLanguageHint = "This model cannot detect the language: choose the one spoken (Translate to English works without).";

    // The language codes of the chosen model (normalized, distinct; empty: the fixed list) and whether a request must name one; read once the model is resident.
    private IReadOnlyList<string> _modelLanguages = [];
    private bool _requiresLanguage;
    private ILoadedModel? _languagesReadFrom;

    private AudioBuffer? _audio;
    private IRecording? _recording;
    private TranscriptFile? _result;
    private IAudioStream? _liveStream;

    // Set on the UI thread by StopListening / Cancel, read by the live run (which may still be loading the model).
    private volatile bool _inputEnded;

    /// <param name="services">The services.</param>
    /// <param name="navigator">Moves to the library and Discover.</param>
    public TranscribePageViewModel(StudioServices services, INavigator navigator)
        : base(services, navigator, ModelKinds.SpeechRecognition, "transcribe", CreateParameters(services))
    {
        Player = new AudioPlayerViewModel(services);
        LanguageIdentifiers = new ModelPickerViewModel(services, ModelKinds.SpokenLanguageIdentification);
        LanguageIdentifiers.PropertyChanged += (_, args) =>
        {
            if (args.PropertyName == nameof(ModelPickerViewModel.HasModels))
            {
                ApplyLanguages();
            }
        };
        Language.PropertyChanged += (_, args) =>
        {
            if (args.PropertyName == nameof(ChoiceParameterViewModel.Selected))
            {
                OnPropertyChanged(nameof(IsAutomaticLanguage));
                OnPropertyChanged(nameof(ShowsLanguageIdentifier));
            }
        };
        Panel.Parameters.OfType<ChoiceParameterViewModel>().First(parameter => parameter.Key == "task").PropertyChanged += (_, args) =>
        {
            if (args.PropertyName == nameof(ChoiceParameterViewModel.Selected))
            {
                ApplyLanguages();
            }
        };
    }

    /// <summary>Whether the chosen model cannot detect the spoken language, so the page offers no "Detect the language" choice unless it translates.</summary>
    public bool RequiresLanguage => _requiresLanguage;

    /// <summary>The resident spoken-language identifiers and the chosen one (the <b>Automatic</b> language of models that need a language).</summary>
    public ModelPickerViewModel LanguageIdentifiers { get; }

    /// <summary>The <b>Automatic</b> language is chosen: the run identifies the language with the chosen identifier.</summary>
    /// <remarks>The list's selection is briefly null while its choices are replaced (the view's two-way binding).</remarks>
    public bool IsAutomaticLanguage => Language.Selected is { Value: AutomaticLanguage };

    /// <summary>The identifier choice is shown: <b>Automatic</b> is chosen for a model that needs a language.</summary>
    public bool ShowsLanguageIdentifier => IsAutomaticLanguage && _requiresLanguage;

    private ChoiceParameterViewModel Language => Panel.Parameters.OfType<ChoiceParameterViewModel>().First(parameter => parameter.Key == "language");

    /// <summary>The player of the chosen or recorded audio.</summary>
    public AudioPlayerViewModel Player { get; }

    /// <inheritdoc/>
    public override string Title => "Transcribe";

    /// <inheritdoc/>
    public override string Icon => "IconMic";

    /// <inheritdoc/>
    public override string KindNoun => "speech to text";

    /// <summary>The typed parameter panel (maps to <see cref="SpeechRecognitionOptions"/>).</summary>
    public ParameterPanelViewModel<SpeechRecognitionOptions> Panel => (ParameterPanelViewModel<SpeechRecognitionOptions>)Parameters;

    /// <summary>The audio file shown as the input (a recording, or the file the user chose).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(AudioName))]
    public partial string AudioPath { get; set; } = "";

    /// <summary>The name of the input file.</summary>
    public string AudioName => Path.GetFileName(AudioPath);

    /// <summary>Length, rate and channels of the input, or why it cannot be read.</summary>
    [ObservableProperty]
    public partial string AudioSummary { get; set; } = "";

    /// <summary>The microphone is recording.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(RecordText))]
    public partial bool IsRecording { get; set; }

    /// <summary>The page is transcribing (a run is queued or running).</summary>
    public bool IsTranscribing => Queue.IsBusy;

    /// <summary>Live mode (the microphone, transcribed while it runs) is chosen; otherwise File mode (a file or a recording, transcribed whole).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsFileMode), nameof(RunHint), nameof(RunText))]
    public partial bool IsLiveMode { get; set; }

    /// <summary>File mode is chosen.</summary>
    public bool IsFileMode
    {
        get => !IsLiveMode;
        set => IsLiveMode = !value;
    }

    partial void OnIsLiveModeChanged(bool value) => OnInputChanged();

    /// <summary>A live transcription is running (from the model's load until the last confirmed text after the microphone closed).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsListening), nameof(ShowsSegments), nameof(ShowsPlaceholder))]
    public partial bool IsLive { get; private set; }

    /// <summary>The microphone of the live transcription is open (the Stop button).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsListening))]
    public partial bool IsMicrophoneOpen { get; private set; }

    /// <summary>The live transcription listens to the microphone now.</summary>
    public bool IsListening => IsLive && IsMicrophoneOpen;

    /// <summary>The confirmed text of the live transcription (final updates, never changes again).</summary>
    [ObservableProperty]
    public partial string LiveConfirmedText { get; private set; } = "";

    /// <summary>The unconfirmed tail of the live transcription (the latest partial update), shown greyed after <see cref="LiveConfirmedText"/>.</summary>
    [ObservableProperty]
    public partial string LivePartialText { get; private set; } = "";

    /// <summary>Where the live transcription stands: audio heard and the latency of the last update (audio received less the end of its text).</summary>
    [ObservableProperty]
    public partial string LiveStatus { get; private set; } = "";

    /// <summary>The segment list is shown (a finished result, not a live transcription in progress).</summary>
    public bool ShowsSegments => HasResult && !IsLive;

    /// <summary>The empty-result placeholder is shown.</summary>
    public bool ShowsPlaceholder => !HasResult && !IsLive;

    /// <summary>The segments of the result, in order.</summary>
    public ObservableCollection<TranscriptSegmentViewModel> Segments { get; } = [];

    /// <summary>The speakers of the result in order of first appearance (a diarizing model such as VibeVoice-ASR); empty for models that do not tell speakers apart.</summary>
    public List<string> SpeakerLabels { get; } = [];

    /// <summary>The segments carry speakers.</summary>
    public bool HasSpeakers => SpeakerLabels.Count > 0;

    /// <summary>The speakers in one line, for the result header.</summary>
    public string SpeakerSummary => SpeakerLabels.Count == 0 ? "" : $"{SpeakerLabels.Count} speaker{(SpeakerLabels.Count == 1 ? "" : "s")}: {string.Join(", ", SpeakerLabels)}";

    /// <summary>The result's whole text.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasResult), nameof(ShowsSegments), nameof(ShowsPlaceholder))]
    public partial string TranscriptText { get; set; } = "";

    /// <summary>The language of the result, or empty.</summary>
    [ObservableProperty]
    public partial string ResultLanguage { get; set; } = "";

    /// <summary>Time, audio length and speed of the last run.</summary>
    [ObservableProperty]
    public partial string ResultSummary { get; set; } = "";

    /// <summary>There is a result to show.</summary>
    public bool HasResult => TranscriptText.Length > 0 || Segments.Count > 0;

    /// <summary>Audio is chosen or recorded.</summary>
    public bool HasAudio => _audio is not null;

    /// <summary>The microphone can be recorded on this machine.</summary>
    public bool CanRecord => Services.Recorder.IsAvailable;

    /// <summary>What records the microphone, or why it cannot.</summary>
    public string RecordHint => Services.Recorder.Description;

    /// <summary>The text of the record button.</summary>
    public string RecordText => IsRecording ? "Stop recording" : "Record";

    /// <summary>Why <see cref="RunCommand"/> cannot run, for the hint under the button; empty when it can.</summary>
    public string RunHint => !HasModel ? "Load a speech-to-text model first."
        : IsLiveMode && !CanRecord ? RecordHint
        : !IsLiveMode && !HasAudio ? "Choose or record audio first."
        : "";

    /// <summary>The text of the run button.</summary>
    public string RunText => IsLiveMode ? "Start listening" : "Transcribe";

    /// <summary>
    /// Takes <paramref name="path"/> as the input: decodes the file (WAV, FLAC, MP3, Ogg Vorbis or Ogg Opus) and shows its length.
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
            Player.Load(audio, path);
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

    /// <inheritdoc/>
    protected override void OnModelChanged(ILoadedModel? model)
    {
        OnInputChanged();
        _languagesReadFrom = model is { State: ResidentState.Ready or ResidentState.Busy } ? model : null;
        _ = RefreshLanguagesAsync(model);
    }

    /// <inheritdoc/>
    /// <remarks>Reads the languages once the chosen model became resident (once per choice: reading leases the model).</remarks>
    protected override void OnModelStateChanged(ILoadedModel model)
    {
        if (model.State is ResidentState.Ready or ResidentState.Busy && !ReferenceEquals(_languagesReadFrom, model))
        {
            _languagesReadFrom = model;
            _ = RefreshLanguagesAsync(model);
        }
    }

    /// <summary>
    /// Reads the languages of the model when it is resident (asking a sleeping model would load it): the language list becomes the model's
    /// <see cref="ISpeechRecognizer.SupportedLanguages"/>, and a model that <see cref="ISpeechRecognizer.RequiresLanguage"/> loses the
    /// "Detect the language" choice (unless the task translates) and preselects a language.
    /// </summary>
    /// <param name="model">The chosen model.</param>
    /// <returns>A task that completes when the language list is updated.</returns>
    internal async Task RefreshLanguagesAsync(ILoadedModel? model)
    {
        IReadOnlyList<string> languages = [];
        bool requires = false;
        if (model is { State: ResidentState.Ready or ResidentState.Busy })
        {
            try
            {
                using var lease = await model.AcquireClientAsync<ISpeechRecognizer>(CancellationToken.None);
                languages = lease.Client.SupportedLanguages.Select(SpeechLanguages.Normalize).OfType<string>().Distinct(StringComparer.Ordinal).ToArray();
                requires = lease.Client.RequiresLanguage;
            }
            catch (Exception error) when (error is NotSupportedException or InvalidOperationException)
            {
                languages = [];
            }
        }

        // The model may have changed while the lease was awaited.
        if (!ReferenceEquals(model, SelectedModel))
        {
            return;
        }

        _modelLanguages = languages;
        _requiresLanguage = requires;
        OnPropertyChanged(nameof(RequiresLanguage));
        ApplyLanguages();
        OnPropertyChanged(nameof(ShowsLanguageIdentifier));
    }

    /// <summary>
    /// Lists the languages of the chosen model (or the fixed list) and, when it needs one and the task transcribes, drops "Detect the language": with a
    /// resident spoken-language identifier it offers <b>Automatic</b> first (the default), otherwise it preselects a language.
    /// </summary>
    private void ApplyLanguages()
    {
        var language = Language;
        bool required = _requiresLanguage && Panel.GetChoice("task") != "translate";
        IReadOnlyList<ParameterChoice> named = _modelLanguages.Count == 0
            ? s_languages[1..]
            : [.. _modelLanguages.Select(code => new ParameterChoice(code, SpeechLanguages.EnglishName(code))).OrderBy(choice => choice.Label, StringComparer.OrdinalIgnoreCase)];
        if (required && LanguageIdentifiers.HasModels)
        {
            language.SetChoices([s_automatic, .. named], AutomaticLanguage);
            language.Hint = AutomaticLanguageHint;
        }
        else if (required)
        {
            language.SetChoices(named, PreferredLanguage(named.Select(choice => choice.Value).ToArray()));
            language.Hint = RequiredLanguageHint;
        }
        else
        {
            language.SetChoices([s_languages[0], .. named], "");
            language.Hint = LanguageHint;
        }
    }

    /// <summary>The language preselected for a model that cannot detect one: the UI culture's language when the model supports it, else English, else the first.</summary>
    /// <param name="codes">The model's language codes.</param>
    internal static string PreferredLanguage(IReadOnlyList<string> codes)
    {
        foreach (string? candidate in new[] { SpeechLanguages.Normalize(CultureInfo.CurrentUICulture.Name), "en" })
        {
            if (candidate is not null && SpeechLanguages.TryMatch(candidate, codes, out var code))
            {
                return code;
            }
        }

        return codes.Count > 0 ? codes[0] : "";
    }

    /// <inheritdoc/>
    protected override void OnBusyChanged()
    {
        OnPropertyChanged(nameof(IsTranscribing));
        RunCommand.NotifyCanExecuteChanged();
    }

    /// <inheritdoc/>
    protected override void Restore(RunRecord record)
    {
        string path = Archive.PathOf(record, TranscriptName);
        if (!File.Exists(path))
        {
            Notice = "The stored transcript is gone.";
            return;
        }

        var file = PageJson.Read(path, StudioJsonContext.Default.TranscriptFile);
        Panel.Apply(record.Options);
        Show(file);
        ResultSummary = string.Join(" · ", record.Metadata.Select(pair => $"{pair.Key}: {pair.Value}"));
        LiveConfirmedText = "";
        LivePartialText = "";
        if (record.Input.TryGetValue("file", out var name))
        {
            AudioPath = name;
        }
    }

    private void OnInputChanged()
    {
        OnPropertyChanged(nameof(HasAudio));
        OnPropertyChanged(nameof(RunHint));
        RunCommand.NotifyCanExecuteChanged();
    }

    private bool CanRun() => HasModel && !IsRecording && (IsLiveMode ? CanRecord && !Queue.IsBusy : HasAudio);

    /// <summary>Opens the file picker for the input audio.</summary>
    [RelayCommand]
    private async Task ChooseFileAsync()
    {
        if (await Services.Platform.PickFileAsync("Choose audio", AudioFiles.Filter, FileFilter.All) is { } file)
        {
            await SetAudioAsync(file);
        }
    }

    /// <summary>Starts recording the microphone, or stops and takes the recording as the input.</summary>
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
            Player.Stop();
            _recording = Services.Recorder.Start(RecordingPath);
            IsRecording = true;
            RunCommand.NotifyCanExecuteChanged();
        }
        catch (Exception error) when (error is IOException or InvalidOperationException or System.ComponentModel.Win32Exception or NotSupportedException)
        {
            Notice = $"The microphone could not be recorded: {error.Message}";
        }
    }

    private string RecordingPath => Path.Combine(Services.Pages.DirectoryFor("transcribe"), "recordings", "recording.wav");

    /// <summary>File mode: transcribes the input with the chosen model and the current parameters. Live mode: starts transcribing the microphone.</summary>
    [RelayCommand(CanExecute = nameof(CanRun))]
    private void Run()
    {
        var model = SelectedModel!;
        var options = Panel.Options;
        var values = Panel.Snapshot();
        var identifier = IdentifierFor(options);
        Panel.Persist();
        Player.Stop();
        if (IsLiveMode)
        {
            ClearResult();
            IsLive = true;
            _inputEnded = false;
            LiveStatus = "Loading the model…";
            Queue.Enqueue("Live transcription", model.Id, context => TranscribeLiveAsync(model, identifier, options, values, context));
            OnPropertyChanged(nameof(IsTranscribing));
            RunCommand.NotifyCanExecuteChanged();
            return;
        }

        var audio = _audio!;
        string name = Path.GetFileName(AudioPath);
        ClearResult();
        Queue.Enqueue(name, model.Id, context => TranscribeAsync(model, identifier, audio, options, values, name, context));
        OnPropertyChanged(nameof(IsTranscribing));
        RunCommand.NotifyCanExecuteChanged();
    }

    /// <summary>The identifier that chooses the language of a run: the chosen one when <b>Automatic</b> is chosen for a model that needs a language and the task transcribes.</summary>
    /// <param name="options">The run's options.</param>
    private ILoadedModel? IdentifierFor(SpeechRecognitionOptions options)
        => IsAutomaticLanguage && _requiresLanguage && !options.Translate ? LanguageIdentifiers.SelectedModel?.Model : null;

    /// <summary>
    /// Leases the identifier (when there is one) and attaches it to the leased recognizer. The wrapper is not disposed on its own: disposing it would dispose
    /// the recognizer, which belongs to its lease; both leases are released by the caller.
    /// </summary>
    /// <param name="recognizer">The leased recognizer.</param>
    /// <param name="identifier">The identifier model, or null to run the recognizer as it is.</param>
    /// <param name="cancellationToken">Cancels the lease.</param>
    /// <returns>The recognizer to run and the identifier's lease (null without an identifier).</returns>
    private static async Task<(ISpeechRecognizer Recognizer, IDisposable? Lease)> AttachIdentifierAsync(ISpeechRecognizer recognizer, ILoadedModel? identifier,
        CancellationToken cancellationToken)
    {
        if (identifier is null)
        {
            return (recognizer, null);
        }

        var lease = await identifier.AcquireClientAsync<ISpokenLanguageIdentifier>(cancellationToken).ConfigureAwait(false);
        return (recognizer.WithLanguageIdentifier(lease.Client), lease);
    }

    /// <summary>The language shown with a result: the code, marked as identified when the language identifier chose it.</summary>
    /// <param name="language">The language of the result.</param>
    /// <param name="identified">The language identifier chose it.</param>
    internal static string LanguageText(string language, bool identified) => identified ? $"{language} (identified)" : language;

    private void ClearResult()
    {
        Notice = "";
        Segments.Clear();
        SpeakerLabels.Clear();
        OnPropertyChanged(nameof(HasSpeakers));
        TranscriptText = "";
        ResultLanguage = "";
        ResultSummary = "";
        LiveConfirmedText = "";
        LivePartialText = "";
        LiveStatus = "";
        _result = null;
    }

    /// <summary>Ends the input of the live transcription: the microphone closes, and the recognizer confirms the rest of the text and finishes.</summary>
    [RelayCommand]
    private void StopListening()
    {
        _inputEnded = true;
        _liveStream?.Stop();
        IsMicrophoneOpen = false;
        if (IsLive)
        {
            LiveStatus = "Finishing the transcript…";
        }
    }

    private async Task TranscribeLiveAsync(ILoadedModel model, ILoadedModel? identifier, SpeechRecognitionOptions options, Dictionary<string, string> values, RunContext context)
    {
        var watch = new Stopwatch();
        var segments = new List<TranscriptSegmentRecord>();
        var confirmed = new System.Text.StringBuilder();
        string? language = options.Language;
        RunOutcome outcome = RunOutcome.Completed;
        string? error = null;
        double heard = 0;
        var latencies = new List<double>();
        try
        {
            context.Report(null, "Loading the model");
            using var lease = await model.AcquireClientAsync<ISpeechRecognizer>(context.CancellationToken).ConfigureAwait(false);
            var (recognizer, identifierLease) = await AttachIdentifierAsync(lease.Client, identifier, context.CancellationToken).ConfigureAwait(false);
            using var identifierScope = identifierLease;
            using var stream = Services.Recorder.StartStream(recognizer.SampleRate);
            _liveStream = stream;
            if (_inputEnded)
            {
                // Stopped while the model was loading.
                stream.Stop();
            }

            watch.Start();
            Services.Dispatcher.Post(() =>
            {
                IsMicrophoneOpen = !_inputEnded;
                LiveStatus = identifier is null ? "Listening — start talking." : "Listening — start talking; the language is identified from the first second of speech.";
            });
            context.Report(null, "Listening");
            try
            {
                await foreach (var update in recognizer.TranscribeLiveAsync(stream.Buffers, options, context.CancellationToken).ConfigureAwait(false))
                {
                    heard = Math.Max(heard, update.Received.TotalSeconds);
                    double latency = Math.Max(0, (update.Received - update.End).TotalSeconds);
                    if (update.Text.Length > 0)
                    {
                        latencies.Add(latency);
                    }

                    language ??= update.Language;
                    string partial = "";
                    if (update.Kind == SpeechRecognitionUpdateKind.Final)
                    {
                        if (update.Text.Length > 0)
                        {
                            confirmed.Append(confirmed.Length == 0 ? update.Text.TrimStart() : update.Text);
                            segments.Add(new TranscriptSegmentRecord(update.Start.TotalSeconds, update.End.TotalSeconds, update.Text, null,
                                update.Words.Count == 0 ? null : [.. update.Words.Select(w => new TranscriptWordRecord(w.Text, w.Start.TotalSeconds, w.End.TotalSeconds))]));
                        }
                    }
                    else
                    {
                        partial = confirmed.Length == 0 ? update.Text.TrimStart() : update.Text;
                    }

                    string text = confirmed.ToString();
                    bool final = update.Kind == SpeechRecognitionUpdateKind.Final;
                    string status = LiveStatusText(heard, latency, !_inputEnded);
                    string? shown = language is null ? null : LanguageText(language, identifier is not null);
                    Services.Dispatcher.Post(() =>
                    {
                        if (shown is not null)
                        {
                            ResultLanguage = shown;
                        }

                        LiveConfirmedText = text;
                        LivePartialText = final ? "" : partial;

                        LiveStatus = status;
                    });
                    context.Report(null, $"{heard:0.0} s heard");
                }
            }
            finally
            {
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

        double seconds = watch.Elapsed.TotalSeconds;
        var file = new TranscriptFile { Segments = segments, Language = language, LanguageIdentified = language is not null && identifier is not null, DurationSeconds = heard };
        file.Text = file.ToText();
        var metadata = new Dictionary<string, string>
        {
            ["mode"] = "live",
            ["audio"] = AudioFormat.Length(TimeSpan.FromSeconds(heard)),
        };
        if (latencies.Count > 0)
        {
            metadata["latency"] = $"{latencies.Average():0.00} s average, {latencies.Max():0.00} s worst";
        }

        if (file.Language is not null)
        {
            metadata["language"] = LanguageText(file.Language, file.LanguageIdentified);
        }

        Services.Dispatcher.Post(() =>
        {
            IsLive = false;
            IsMicrophoneOpen = false;
            LiveStatus = "";
            LivePartialText = "";
            LiveConfirmedText = file.Text;
            if (outcome == RunOutcome.Completed)
            {
                Show(file);
                ResultSummary = string.Join(" · ", metadata.Select(pair => $"{pair.Key}: {pair.Value}"));
            }

            RunCommand.NotifyCanExecuteChanged();
        });
        Store(model, "Live transcription", new Dictionary<string, string> { ["mode"] = "live" }, values, metadata, file, outcome, error, seconds, context);
    }

    // "Listening · 12.4 s heard · latency 0.8 s": latency is the audio received when the update was made less the end of its text.
    internal static string LiveStatusText(double heard, double latency, bool listening)
        => $"{(listening ? "Listening" : "Finishing")} · {heard:0.0} s heard · latency {latency:0.0} s";

    private async Task TranscribeAsync(ILoadedModel model, ILoadedModel? identifier, AudioBuffer audio, SpeechRecognitionOptions options, Dictionary<string, string> values,
        string name, RunContext context)
    {
        var watch = Stopwatch.StartNew();
        var segments = new List<TranscriptSegmentRecord>();
        string? language = options.Language;
        RunOutcome outcome = RunOutcome.Completed;
        string? error = null;
        try
        {
            context.Report(null, "Loading the model");
            using var lease = await model.AcquireClientAsync<ISpeechRecognizer>(context.CancellationToken).ConfigureAwait(false);
            var (recognizer, identifierLease) = await AttachIdentifierAsync(lease.Client, identifier, context.CancellationToken).ConfigureAwait(false);
            using var identifierScope = identifierLease;
            context.Report(0, identifier is null ? "Transcribing" : "Identifying the language");
            double total = Math.Max(0.001, audio.Duration.TotalSeconds);
            await foreach (var segment in recognizer.TranscribeStreamingAsync(audio, options, context.CancellationToken).ConfigureAwait(false))
            {
                var record = new TranscriptSegmentRecord(segment.Start.TotalSeconds, segment.End.TotalSeconds, segment.Text, segment.Speaker,
                    segment.Words.Count == 0 ? null : [.. segment.Words.Select(w => new TranscriptWordRecord(w.Text, w.Start.TotalSeconds, w.End.TotalSeconds))]);
                segments.Add(record);
                if (language is null && segment.Language is { } detected)
                {
                    language = detected;
                    string shown = LanguageText(detected, identifier is not null);
                    Services.Dispatcher.Post(() => ResultLanguage = shown);
                }

                Services.Dispatcher.Post(() => AddSegment(record));
                context.Report(Math.Min(1, record.End / total), $"{TranscriptFile.Clock(record.End, '.')[3..8]} of {AudioFormat.Length(audio.Duration)}");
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
        var file = new TranscriptFile { Segments = segments, Language = language, LanguageIdentified = language is not null && identifier is not null, DurationSeconds = audio.Duration.TotalSeconds };
        file.Text = file.ToText();
        var metadata = new Dictionary<string, string>
        {
            ["audio"] = AudioFormat.Length(audio.Duration),
            ["time"] = $"{seconds:0.0} s",
            ["speed"] = $"{audio.Duration.TotalSeconds / Math.Max(0.001, seconds):0.#}x real time",
        };
        if (file.Language is not null)
        {
            metadata["language"] = LanguageText(file.Language, file.LanguageIdentified);
        }

        if (outcome == RunOutcome.Completed)
        {
            Services.Dispatcher.Post(() =>
            {
                Show(file);
                ResultSummary = string.Join(" · ", metadata.Select(pair => $"{pair.Key}: {pair.Value}"));
            });
        }

        Store(model, name, new Dictionary<string, string> { ["file"] = name }, values, metadata, file, outcome, error, seconds, context);
    }

    private void Store(ILoadedModel model, string title, Dictionary<string, string> input, Dictionary<string, string> values, Dictionary<string, string> metadata,
        TranscriptFile file, RunOutcome outcome, string? error, double seconds, RunContext context)
    {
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
            Preview = file.Text.Length > 240 ? file.Text[..240] + "…" : file.Text,
            Files = outcome == RunOutcome.Completed ? ["transcript.txt", "transcript.srt", "transcript.vtt", TranscriptName] : [],
        };
        var files = outcome != RunOutcome.Completed ? null : new Dictionary<string, byte[]>
        {
            ["transcript.txt"] = System.Text.Encoding.UTF8.GetBytes(file.ToText() + "\n"),
            ["transcript.srt"] = System.Text.Encoding.UTF8.GetBytes(file.ToSrt()),
            ["transcript.vtt"] = System.Text.Encoding.UTF8.GetBytes(file.ToVtt()),
            [TranscriptName] = JsonSerializer.SerializeToUtf8Bytes(file, StudioJsonContext.Default.TranscriptFile),
        };
        if (outcome != RunOutcome.Cancelled)
        {
            Archived(record, files);
        }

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

    private void AddSegment(TranscriptSegmentRecord record)
    {
        var view = new TranscriptSegmentViewModel(record);
        if (view.HasSpeaker)
        {
            int index = SpeakerLabels.IndexOf(view.Speaker);
            if (index < 0)
            {
                SpeakerLabels.Add(view.Speaker);
                index = SpeakerLabels.Count - 1;
            }

            view.ColorIndex = index;
        }

        Segments.Add(view);
        OnPropertyChanged(nameof(HasSpeakers));
        OnPropertyChanged(nameof(SpeakerSummary));
    }

    private void Show(TranscriptFile file)
    {
        _result = file;
        Segments.Clear();
        SpeakerLabels.Clear();
        foreach (var segment in file.Segments)
        {
            AddSegment(segment);
        }

        TranscriptText = file.ToText();
        ResultLanguage = file.Language is null ? "" : LanguageText(file.Language, file.LanguageIdentified);
        OnPropertyChanged(nameof(HasResult));
    }

    /// <summary>Copies the transcript's text to the clipboard.</summary>
    [RelayCommand]
    private Task CopyAsync() => Services.Platform.CopyTextAsync(TranscriptText);

    /// <summary>Saves the transcript as <c>txt</c>, <c>srt</c> or <c>vtt</c> where the user chooses.</summary>
    /// <param name="format">The extension.</param>
    [RelayCommand]
    private async Task ExportAsync(string format)
    {
        if (_result is not { } file)
        {
            return;
        }

        string text = format switch
        {
            "srt" => file.ToSrt(),
            "vtt" => file.ToVtt(),
            _ => file.ToText() + "\n",
        };
        string stem = Path.GetFileNameWithoutExtension(AudioPath);
        await Exporter.SaveTextAsync(Services.Platform, "Export transcript", $"{(stem.Length == 0 ? "transcript" : stem)}.{format}", text);
    }

    /// <summary>Cancels the queued and running transcriptions (a live one closes the microphone).</summary>
    [RelayCommand]
    private void Cancel()
    {
        _inputEnded = true;
        Queue.CancelAll();
        _liveStream?.Stop();
    }

    private static ParameterPanelViewModel<SpeechRecognitionOptions> CreateParameters(StudioServices services)
    {
        ParameterViewModel[] parameters =
        [
            new ChoiceParameterViewModel("language", "Language", LanguageHint, s_languages),
            new ChoiceParameterViewModel("task", "Task", "Translate writes English whatever the language spoken.",
                [new("transcribe", "Transcribe"), new("translate", "Translate to English")]),
            new ChoiceParameterViewModel("timestamps", "Timestamps", "Segments carry start and end times, Words also time every word (subtitles); without them the model decodes one segment per 30 s window.",
                [new("segment", "Segments"), new("word", "Words"), new("none", "None")]),
            new NumberParameterViewModel("beam", "Beam size", "1 is greedy decoding; more beams are slower and usually more accurate.", 1, 8, 1, 1),
            new BoolParameterViewModel("condition", "Condition on previous text", "Prompt each 30 s window with the text so far (long recordings)."),
            new BoolParameterViewModel("fallback", "Retry failed windows", "Decode a window again at rising temperatures when its text repeats itself or is unlikely (Whisper)."),
            new TextParameterViewModel("prompt", "Prompt", "Names and terms that should be spelled right.", "Optional initial prompt"),
            new NumberParameterViewModel("interval", "Live update interval (s)", "Live mode: how much new audio triggers the next update. Shorter shows text sooner; models that re-decode (Whisper) then run more passes.", 0.25, 5, 0.25, 1),
        ];
        ParameterPreset[] presets =
        [
            new("Fast", new() { ["beam"] = "1", ["timestamps"] = "segment" }, BuiltIn: true),
            new("Accurate", new() { ["beam"] = "5", ["timestamps"] = "segment" }, BuiltIn: true),
            new("Long recording", new() { ["beam"] = "1", ["condition"] = "true", ["fallback"] = "true", ["timestamps"] = "segment" }, BuiltIn: true),
            new("Subtitles", new() { ["beam"] = "1", ["fallback"] = "true", ["timestamps"] = "word" }, BuiltIn: true),
        ];
        return new ParameterPanelViewModel<SpeechRecognitionOptions>(services.Pages, "transcribe", parameters, panel => new SpeechRecognitionOptions
        {
            // Automatic: no language in the request; the run attaches the language identifier (IdentifierFor).
            Language = panel.GetChoice("language") is { Length: > 0 } language and not AutomaticLanguage ? language : null,
            Translate = panel.GetChoice("task") == "translate",
            Timestamps = panel.GetChoice("timestamps") switch
            {
                "none" => TimestampGranularity.None,
                "word" => TimestampGranularity.Word,
                _ => TimestampGranularity.Segment,
            },
            TemperatureFallback = panel.GetBool("fallback") ? TemperatureFallbackOptions.Whisper : null,
            BeamSize = panel.GetInt("beam"),
            ConditionOnPreviousText = panel.GetBool("condition"),
            Prompt = panel.GetText("prompt") is { Length: > 0 } prompt ? prompt : null,
            Live = new LiveTranscriptionOptions { UpdateInterval = TimeSpan.FromSeconds(Math.Max(0.05, panel.GetNumber("interval"))) },
        }, presets);
    }
}
