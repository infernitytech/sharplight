using System.Collections.ObjectModel;
using System.Diagnostics;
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
using Sharplight.Studio.ViewModels.Inference;
using Sharplight.Studio.ViewModels.Inference.Parameters;

namespace Sharplight.Studio.ViewModels.Audio;

/// <summary>
/// The Audio page, for the audio kinds that are not speech: an audio codec (<c>audio-codec</c>: the input is encoded to codes and decoded again, the
/// reconstruction can be played and exported), a voice activity detector (<c>voice-activity</c>: the speech segments of the input on a timeline), an audio-text
/// embedding model (<c>audio-embedding</c>: zero-shot tagging of the input with candidate texts), a music generator (<c>music-generation</c>: music from a prompt,
/// played and exported), a source separator (<c>audio-separation</c>: the stems of the input, each played and exported on its own) and a spoken-language
/// identifier (<c>spoken-language-identification</c>: the most probable languages of the input with their probabilities, #2880).
/// The mode follows the kind of the chosen model. Built from the shared inference blocks; playback is the Speak page's (the system's player program).
/// </summary>
internal sealed partial class AudioPageViewModel : InferencePageViewModel
{
    private const string AudioName = "reconstruction.wav";
    private const string SegmentsName = "segments.txt";
    private const string MusicName = "music.wav";
    private const string TagsName = "tags.txt";
    private const string LanguagesName = "languages.txt";

    /// <summary>How many languages the Identify language mode lists.</summary>
    internal const int IdentifiedLanguages = 5;

    private AudioBuffer? _audio;
    private string? _resultPath;
    private AudioGeneratorTraits? _generatorTraits;
    private ILoadedModel? _traitsReadFrom;

    /// <param name="services">The services.</param>
    /// <param name="navigator">Moves to the library and Discover.</param>
    public AudioPageViewModel(StudioServices services, INavigator navigator)
        : base(services, navigator, [ModelKinds.AudioCodec, ModelKinds.VoiceActivity, ModelKinds.AudioEmbedding, ModelKinds.MusicGeneration, ModelKinds.AudioGeneration, ModelKinds.AudioSeparation, ModelKinds.SpokenLanguageIdentification], "audio", CreateParameters(services))
    {
        InputPlayer = new AudioPlayerViewModel(services);
        ResultPlayer = new AudioPlayerViewModel(services);
        CodecVoiceParameter.PropertyChanged += (_, _) => UpdateSavedCodecVoiceChosen();
        ApplyMode();
    }

    /// <summary>The player of the chosen input audio.</summary>
    public AudioPlayerViewModel InputPlayer { get; }

    /// <summary>The player of the reconstruction or the generated audio.</summary>
    public AudioPlayerViewModel ResultPlayer { get; }

    /// <inheritdoc/>
    public override string Title => "Audio";

    /// <inheritdoc/>
    public override string Icon => "IconWave";

    /// <inheritdoc/>
    public override string KindNoun => "audio";

    /// <summary>The typed parameter panel.</summary>
    public ParameterPanelViewModel<AudioSettings> Panel => (ParameterPanelViewModel<AudioSettings>)Parameters;

    /// <summary>What the chosen model does (from its kind).</summary>
    public AudioMode Mode { get; private set; }

    /// <summary>The audio file shown as the input.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(AudioName2))]
    public partial string AudioPath { get; set; } = "";

    /// <summary>The name of the input file.</summary>
    public string AudioName2 => Path.GetFileName(AudioPath);

    /// <summary>Length, rate and channels of the input, or why it cannot be read.</summary>
    [ObservableProperty]
    public partial string AudioSummary { get; set; } = "";

    /// <summary>The page is running (a run is queued or running).</summary>
    public bool IsRunning => Queue.IsBusy;

    /// <summary>Audio is chosen.</summary>
    public bool HasAudio => _audio is not null;

    /// <summary>The speech segments of the last voice activity run.</summary>
    public ObservableCollection<SpeechSegmentViewModel> Segments { get; } = [];

    /// <summary>The prompt of the music generator.</summary>
    [ObservableProperty]
    public partial string Prompt { get; set; } = "";

    /// <summary>The lyrics of a song with section tags (<c>[verse]</c>, <c>[chorus]</c>), for diffusion music models (ACE-Step); empty for an instrumental.</summary>
    [ObservableProperty]
    public partial string Lyrics { get; set; } = "";

    /// <summary>What the audio should not sound like, for diffusion models with a negative prompt (Stable Audio Open); empty for none.</summary>
    [ObservableProperty]
    public partial string NegativePrompt { get; set; } = "";

    /// <summary>
    /// The page shows the lyrics: the chosen model is a diffusion music generator (kind <c>audio-generation</c>) that sings (ACE-Step; assumed until the model is resident and
    /// says what it can do).
    /// </summary>
    public bool IsLyricMusic => Mode == AudioMode.Music && SelectedModel?.Kind == ModelKinds.AudioGeneration && (_generatorTraits?.Lyrics ?? true);

    /// <summary>The page shows the negative prompt: the chosen model is a diffusion generator that takes one (Stable Audio Open).</summary>
    public bool IsNegativePromptMusic => Mode == AudioMode.Music && SelectedModel?.Kind == ModelKinds.AudioGeneration && _generatorTraits?.NegativePrompt == true;

    /// <summary>The candidate texts of zero-shot tagging, one per line.</summary>
    [ObservableProperty]
    public partial string Labels { get; set; } = "speech\nmusic\nsinging\na dog barking\napplause\ntraffic noise";

    /// <summary>The tagging result.</summary>
    public ObservableCollection<TagScoreViewModel> Tags { get; } = [];

    /// <summary>The stems of the last separation.</summary>
    public ObservableCollection<StemViewModel> StemResults { get; } = [];

    /// <summary>The page shows the tagging input and result.</summary>
    public bool IsTagging => Mode == AudioMode.Tagging;

    /// <summary>The page shows the prompt (music generation).</summary>
    public bool IsMusic => Mode == AudioMode.Music;

    /// <summary>The page shows the stems.</summary>
    public bool IsSeparation => Mode == AudioMode.Separation;

    /// <summary>The page takes an input audio file (every mode but music generation, where melody models take an optional reference melody).</summary>
    public bool NeedsAudio => Mode != AudioMode.Music || IsMelodyMusic;

    /// <summary>
    /// The chosen model is a MusicGen melody model (judged by its id until it is resident; the generator's <see cref="IMusicGenerator.Capabilities"/> decides): the
    /// input audio, when one is chosen, is the melody the music follows.
    /// </summary>
    public bool IsMelodyMusic => Mode == AudioMode.Music && SelectedModel?.Kind == ModelKinds.MusicGeneration
        && SelectedModel.Id.Contains("melody", StringComparison.OrdinalIgnoreCase);

    /// <summary>The page shows the codec result (the reconstruction).</summary>
    public bool IsCodec => Mode == AudioMode.Codec;

    /// <summary>The page shows the voice activity result (the segments).</summary>
    public bool IsVoiceActivity => Mode == AudioMode.VoiceActivity;

    /// <summary>The page identifies the spoken language of the input (a spoken-language identifier).</summary>
    public bool IsLanguageIdentification => Mode == AudioMode.LanguageIdentification;

    /// <summary>The result is a list of scored labels (tagging candidates or identified languages).</summary>
    public bool ShowsScores => Mode is AudioMode.Tagging or AudioMode.LanguageIdentification;

    /// <summary>The text of the run button.</summary>
    public string RunText => Mode switch
    {
        AudioMode.Codec => "Round trip",
        AudioMode.VoiceActivity => "Find speech",
        AudioMode.Tagging => "Tag",
        AudioMode.Music => "Generate",
        AudioMode.Separation => "Separate",
        AudioMode.LanguageIdentification => "Identify language",
        _ => "Run",
    };

    /// <summary>What the chosen mode does, for the hint above the input.</summary>
    public string ModeDescription => Mode switch
    {
        AudioMode.Codec => "The codec encodes the audio to discrete codes and decodes them again; play the reconstruction and compare.",
        AudioMode.VoiceActivity => "The detector marks the stretches of speech on a timeline.",
        AudioMode.Tagging => "Score the audio against candidate texts (zero-shot tagging): the best match is what the model hears.",
        AudioMode.Music => IsMelodyMusic
            ? "Describe the music and optionally choose a melody (an audio file) for it to follow; the model generates it. Play it and save it as a WAV file."
            : "Describe the music or sound; the model generates it. Play it and save it as a WAV file.",
        AudioMode.Separation => "Split the mixture into its stems; play and save each one.",
        AudioMode.LanguageIdentification => $"Identify the language spoken in the recording (its first 30 s): the {IdentifiedLanguages} most probable languages with their probabilities. "
            + "On the Transcribe page this model also gives models that need a language an Automatic choice.",
        _ => "Load an audio codec or a voice activity model to start.",
    };

    /// <summary>Length, codes and error (codec) or segment count (voice activity) of the last run.</summary>
    [ObservableProperty]
    public partial string ResultSummary { get; set; } = "";

    /// <summary>A result is ready.</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(SaveCommand))]
    public partial bool HasResult { get; set; }

    /// <summary>A reconstruction is ready to play and export.</summary>
    public bool HasReconstruction => HasResult && (IsCodec || IsMusic);

    /// <summary>Why <see cref="RunCommand"/> cannot run, for the hint under the button; empty when it can.</summary>
    public string RunHint => !HasModel ? "Load an audio model first (codec, voice activity, CLAP, MusicGen or Demucs)." : IsMusic ? (Prompt.Trim().Length == 0 ? "Type a prompt first." : "")
        : !HasAudio ? "Choose audio first." : IsTagging && TagCandidates().Count == 0 ? "Type at least one candidate text." : "";

    /// <summary>
    /// Takes <paramref name="path"/> as the input: decodes the file and shows its length. Unreadable or unsupported files are refused with a notice.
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

    /// <inheritdoc/>
    protected override void OnModelChanged(ILoadedModel? model)
    {
        var before = Mode;
        _generatorTraits = null;
        _traitsReadFrom = null;
        LongAudioParameter.SetDefault(LongAudioFirst);
        ApplyMode();
        if (Mode != before)
        {
            ClearResult();
        }

        if (model is { State: ResidentState.Ready or ResidentState.Busy })
        {
            _traitsReadFrom = model;
            _ = RefreshTraitsAsync(model);
        }

        _ = RefreshCodecVoicesAsync(model, null);
    }

    /// <inheritdoc/>
    /// <remarks>Reads what a diffusion audio generator offers once the chosen model became resident (once per choice: reading leases the model).</remarks>
    protected override void OnModelStateChanged(ILoadedModel model)
    {
        if (model.State is ResidentState.Ready or ResidentState.Busy && !ReferenceEquals(_traitsReadFrom, model))
        {
            _traitsReadFrom = model;
            _ = RefreshTraitsAsync(model);
            _ = RefreshCodecVoicesAsync(model, null);
        }
    }

    /// <summary>Reads the traits of a resident diffusion audio generator (asking a sleeping model would load it) and shows the options it has.</summary>
    /// <param name="model">The chosen model.</param>
    /// <returns>A task that completes when the options are shown.</returns>
    internal async Task RefreshTraitsAsync(ILoadedModel model)
    {
        if (model.Kind == ModelKinds.AudioEmbedding)
        {
            await RefreshLongAudioDefaultAsync(model);
            return;
        }

        if (model.Kind != ModelKinds.AudioGeneration)
        {
            return;
        }

        AudioGeneratorTraits? traits = null;
        try
        {
            using var lease = await model.AcquireClientAsync<IAudioGenerator>(CancellationToken.None);
            traits = AudioGeneratorTraits.For(lease.Client);
        }
        catch (Exception error) when (error is NotSupportedException or InvalidOperationException)
        {
            traits = null;
        }

        if (!ReferenceEquals(SelectedModel, model))
        {
            return;
        }

        bool changed = traits != _generatorTraits;
        _generatorTraits = traits;
        if (changed && traits?.DefaultGuidance is { } guidance)
        {
            // A guided diffusion model starts from its own guidance scale (Stable Audio: 7) instead of the token sampler's.
            Panel.Parameters.OfType<NumberParameterViewModel>().First(candidate => candidate.Key == "guidance").Value = guidance;
        }

        ApplyMode();
    }

    /// <summary>
    /// Makes <see cref="LongAudioMode.Fusion"/> the default of the tagging mode's *Long audio* setting for a resident CLAP fusion model (encoder config
    /// <see cref="AudioEmbedderGraphs.ViewsKey"/> above 1), else <see cref="LongAudioMode.First"/>; a choice the user made stays.
    /// </summary>
    /// <param name="model">The chosen audio-embedding model.</param>
    private async Task RefreshLongAudioDefaultAsync(ILoadedModel model)
    {
        bool fusion;
        try
        {
            using var lease = await model.AcquireClientAsync<IAudioEmbedder>(CancellationToken.None);
            fusion = AudioEmbedderTraits.HasFusion(lease.Client);
        }
        catch (Exception error) when (error is NotSupportedException or InvalidOperationException)
        {
            fusion = false;
        }

        if (ReferenceEquals(SelectedModel, model))
        {
            LongAudioParameter.SetDefault(fusion ? LongAudioFusion : LongAudioFirst);
        }
    }

    private ChoiceParameterViewModel LongAudioParameter => Panel.Parameters.OfType<ChoiceParameterViewModel>().First(candidate => candidate.Key == "longaudio");

    /// <inheritdoc/>
    protected override void OnBusyChanged()
    {
        OnPropertyChanged(nameof(IsRunning));
        RunCommand.NotifyCanExecuteChanged();
    }

    /// <inheritdoc/>
    protected override void Restore(RunRecord record)
    {
        Panel.Apply(record.Options);
        ClearResult();
        string audio = Archive.PathOf(record, AudioName);
        string segments = Archive.PathOf(record, SegmentsName);
        if (File.Exists(audio))
        {
            ShowReconstruction(audio, string.Join(" · ", record.Metadata.Select(pair => $"{pair.Key}: {pair.Value}")));
        }
        else if (File.Exists(Archive.PathOf(record, MusicName)))
        {
            Prompt = record.Input.TryGetValue("prompt", out var prompt) ? prompt : Prompt;
            Lyrics = record.Input.TryGetValue("lyrics", out var lyricText) ? lyricText : "";
            NegativePrompt = record.Input.TryGetValue("negative", out var negativeText) ? negativeText : "";
            ShowReconstruction(Archive.PathOf(record, MusicName), string.Join(" · ", record.Metadata.Select(pair => $"{pair.Key}: {pair.Value}")));
        }
        else if (File.Exists(Archive.PathOf(record, TagsName)))
        {
            ShowTags(ParseTags(File.ReadAllLines(Archive.PathOf(record, TagsName))), string.Join(" · ", record.Metadata.Select(pair => $"{pair.Key}: {pair.Value}")));
        }
        else if (File.Exists(Archive.PathOf(record, LanguagesName)))
        {
            ShowTags(ParseTags(File.ReadAllLines(Archive.PathOf(record, LanguagesName))), string.Join(" · ", record.Metadata.Select(pair => $"{pair.Key}: {pair.Value}")));
        }
        else if (record.Files.Any(file => file.StartsWith("stem-", StringComparison.Ordinal)))
        {
            ShowStems(record.Files.Where(file => file.StartsWith("stem-", StringComparison.Ordinal)).Select(file => (file[5..^4], Archive.PathOf(record, file))).ToList(),
                string.Join(" · ", record.Metadata.Select(pair => $"{pair.Key}: {pair.Value}")));
        }
        else if (File.Exists(segments))
        {
            double total = record.Metadata.TryGetValue("seconds", out var seconds) && double.TryParse(seconds, System.Globalization.CultureInfo.InvariantCulture, out double parsed) ? parsed : 1;
            ShowSegments(ParseSegments(File.ReadAllLines(segments)), TimeSpan.FromSeconds(total), string.Join(" · ", record.Metadata.Select(pair => $"{pair.Key}: {pair.Value}")));
        }
        else
        {
            Notice = "The stored result is gone.";
        }
    }

    private void ApplyMode()
    {
        var kind = SelectedModel?.Kind;
        Mode = kind switch
        {
            ModelKinds.AudioCodec => AudioMode.Codec,
            ModelKinds.VoiceActivity => AudioMode.VoiceActivity,
            ModelKinds.AudioEmbedding => AudioMode.Tagging,
            ModelKinds.MusicGeneration or ModelKinds.AudioGeneration => AudioMode.Music,
            ModelKinds.AudioSeparation => AudioMode.Separation,
            ModelKinds.SpokenLanguageIdentification => AudioMode.LanguageIdentification,
            _ => AudioMode.None,
        };
        Panel.SetVisible("codebooks", Mode == AudioMode.Codec);
        Panel.SetVisible("codecvoice", Mode == AudioMode.Codec && IsVoicedCodec);
        Panel.SetVisible("topk", Mode == AudioMode.Tagging);
        Panel.SetVisible("longaudio", Mode == AudioMode.Tagging);
        Panel.SetVisible("overlap", Mode == AudioMode.Separation);
        bool diffusionMusic = Mode == AudioMode.Music && kind == ModelKinds.AudioGeneration;
        bool tokenMusic = Mode == AudioMode.Music && !diffusionMusic;
        foreach (string key in (string[])["duration", "seed"])
        {
            Panel.SetVisible(key, Mode == AudioMode.Music);
        }

        // Token-sampling music (MusicGen) has guidance, greedy, temperature and top-k; a diffusion model (ACE-Step) has steps, shift, a lyrics language and, unless it is
        // distilled (turbo), guidance. Sampling does not exist there.
        foreach (string key in (string[])["greedy", "temperature", "musictopk"])
        {
            Panel.SetVisible(key, tokenMusic);
        }

        // Until the model is resident and says what it can do (its traits), a diffusion model is taken to be ACE-Step: guided unless it is the distilled turbo model.
        bool distilled = diffusionMusic && SelectedModel!.Id.Contains("turbo", StringComparison.OrdinalIgnoreCase);
        Panel.SetVisible("guidance", tokenMusic || diffusionMusic && (_generatorTraits?.Guidance ?? !distilled));
        Panel.SetVisible("musicsteps", diffusionMusic);
        Panel.SetVisible("shift", diffusionMusic && (_generatorTraits?.Shift ?? true));
        Panel.SetVisible("musiclanguage", diffusionMusic && (_generatorTraits?.Lyrics ?? true));

        foreach (string key in (string[])["threshold", "minspeech", "minsilence", "pad"])
        {
            Panel.SetVisible(key, Mode == AudioMode.VoiceActivity);
        }

        OnPropertyChanged(nameof(Mode));
        OnPropertyChanged(nameof(IsCodec));
        OnPropertyChanged(nameof(IsVoiceActivity));
        OnPropertyChanged(nameof(IsTagging));
        OnPropertyChanged(nameof(IsMusic));
        OnPropertyChanged(nameof(IsLyricMusic));
        OnPropertyChanged(nameof(IsNegativePromptMusic));
        OnPropertyChanged(nameof(IsSeparation));
        OnPropertyChanged(nameof(IsLanguageIdentification));
        OnPropertyChanged(nameof(ShowsScores));
        OnPropertyChanged(nameof(NeedsAudio));
        OnPropertyChanged(nameof(RunText));
        OnPropertyChanged(nameof(ModeDescription));
        OnPropertyChanged(nameof(RunHint));
        RunCommand.NotifyCanExecuteChanged();
    }

    private void OnInputChanged()
    {
        OnPropertyChanged(nameof(HasAudio));
        OnPropertyChanged(nameof(RunHint));
        RunCommand.NotifyCanExecuteChanged();
    }

    private void ClearResult()
    {
        ResultPlayer.Clear();
        ClearStems();
        Segments.Clear();
        Tags.Clear();
        HasResult = false;
        ResultSummary = "";
        _resultPath = null;
        OnPropertyChanged(nameof(HasReconstruction));
    }

    private bool CanRun() => HasModel && Mode switch
    {
        AudioMode.None => false,
        AudioMode.Music => Prompt.Trim().Length > 0,
        AudioMode.Tagging => HasAudio && TagCandidates().Count > 0,
        _ => HasAudio,
    };

    partial void OnPromptChanged(string value)
    {
        OnPropertyChanged(nameof(RunHint));
        RunCommand.NotifyCanExecuteChanged();
    }

    partial void OnLabelsChanged(string value)
    {
        OnPropertyChanged(nameof(RunHint));
        RunCommand.NotifyCanExecuteChanged();
    }

    private List<string> TagCandidates() => [.. Labels.Split('\n', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries)];

    /// <summary>Opens the file picker for the input audio.</summary>
    [RelayCommand]
    private async Task ChooseFileAsync()
    {
        if (await Services.Platform.PickFileAsync("Choose audio", AudioFiles.Filter, FileFilter.All) is { } file)
        {
            await SetAudioAsync(file);
        }
    }

    /// <summary>Runs the chosen model on the input with the current parameters.</summary>
    [RelayCommand(CanExecute = nameof(CanRun))]
    private void Run()
    {
        var model = SelectedModel!;
        var audio = _audio;
        var settings = Panel.Options;
        var mode = Mode;
        var values = Panel.Snapshot();
        string prompt = Prompt.Trim();
        string lyrics = Lyrics.Trim();
        string negative = NegativePrompt.Trim();
        var candidates = TagCandidates();
        string? codecVoice = ChosenCodecVoice;
        string name = mode == AudioMode.Music ? (prompt.Length > 60 ? prompt[..60] + "..." : prompt) : Path.GetFileName(AudioPath);
        Panel.Persist();
        Notice = "";
        ClearResult();
        Queue.Enqueue(name, model.Id, context => RunAsync(model, mode, audio, settings, values, name, prompt, lyrics, negative, candidates, codecVoice, context));
        OnPropertyChanged(nameof(IsRunning));
        RunCommand.NotifyCanExecuteChanged();
    }

    private async Task RunAsync(ILoadedModel model, AudioMode mode, AudioBuffer? audio, AudioSettings settings, Dictionary<string, string> values, string name, string prompt,
        string lyrics, string negative, List<string> candidates, string? codecVoice, RunContext context)
    {
        var watch = Stopwatch.StartNew();
        RunOutcome outcome = RunOutcome.Completed;
        string? error = null;
        var metadata = new Dictionary<string, string>();
        Dictionary<string, byte[]>? files = null;
        List<SpeechSegment>? segments = null;
        List<(string Label, double Score)>? tags = null;
        List<(string Name, string File)>? stems = null;
        string? musicFile = null;
        try
        {
            context.Report(null, "Loading the model");
            if (mode == AudioMode.Music)
            {
                AudioGenerationResult generated;
                if (model.Kind == ModelKinds.AudioGeneration)
                {
                    // Diffusion audio models: prompt, lyrics and their language (ACE-Step), a negative prompt (Stable Audio), duration, steps, shift and seed; guidance only where
                    // the page offers it.
                    using var lease = await model.AcquireClientAsync<IAudioGenerator>(context.CancellationToken).ConfigureAwait(false);
                    var request = settings.Generation with
                    {
                        Prompt = prompt,
                        Lyrics = lyrics.Length == 0 ? null : lyrics,
                        NegativePrompt = negative.Length == 0 ? null : negative,
                        Duration = settings.Generation.Duration > lease.Client.MaxDuration ? lease.Client.MaxDuration : settings.Generation.Duration,
                    };
                    context.Report(null, "Generating");
                    generated = await GenerateAsync(lease.Client.GenerateStreamingAsync(request, settings.GenerationOptions, context.CancellationToken), context).ConfigureAwait(false);
                }
                else
                {
                    using var lease = await model.AcquireClientAsync<IMusicGenerator>(context.CancellationToken).ConfigureAwait(false);
                    context.Report(null, "Generating");
                    var request = settings.Music with
                    {
                        Prompt = prompt,
                        Duration = TimeSpan.FromSeconds(Math.Min(30, settings.Music.Duration.TotalSeconds)),
                        Melody = lease.Client.Capabilities.SupportsMelody ? audio : null,
                    };
                    generated = await GenerateAsync(lease.Client.GenerateStreamingAsync(request, settings.MusicOptions, context.CancellationToken), context).ConfigureAwait(false);
                }

                using var owned = generated;
                var music = generated.Audio;
                byte[] stored = Services.Encoder.EncodeToArray(music);
                files = new Dictionary<string, byte[]> { [MusicName] = stored };
                musicFile = MusicName;
                metadata["length"] = $"{music.Duration.TotalSeconds:0.0} s at {music.SampleRate / 1000.0:0.#} kHz";
            }
            else if (mode == AudioMode.Tagging)
            {
                using var lease = await model.AcquireClientAsync<IAudioEmbedder>(context.CancellationToken).ConfigureAwait(false);
                context.Report(null, "Listening");
                var result = await lease.Client.ClassifyZeroShotAsync(audio!, candidates, settings.Tagging, context.CancellationToken).ConfigureAwait(false);
                tags = [.. result.Predictions.Select(p => (p.Label, (double)p.Score))];
                files = new Dictionary<string, byte[]>
                {
                    [TagsName] = System.Text.Encoding.UTF8.GetBytes(string.Concat(tags.Select(t => FormattableString.Invariant($"{t.Label}\t{t.Score:0.0000}\n")))),
                };
                metadata["best"] = tags.Count > 0 ? tags[0].Label : "";
            }
            else if (mode == AudioMode.LanguageIdentification)
            {
                using var lease = await model.AcquireClientAsync<ISpokenLanguageIdentifier>(context.CancellationToken).ConfigureAwait(false);
                context.Report(null, "Listening");
                var identified = await lease.Client.IdentifyAsync(audio!, new SpokenLanguageIdentificationOptions { TopK = IdentifiedLanguages },
                    context.CancellationToken).ConfigureAwait(false);
                tags = [.. identified.Languages.Select(l => (LanguageLabel(l.Label), (double)l.Score))];
                files = new Dictionary<string, byte[]>
                {
                    [LanguagesName] = System.Text.Encoding.UTF8.GetBytes(string.Concat(tags.Select(t => FormattableString.Invariant($"{t.Label}\t{t.Score:0.0000}\n")))),
                };
                metadata["language"] = identified.Language is { } best ? LanguageLabel(best) : "";
            }
            else if (mode == AudioMode.Separation)
            {
                using var lease = await model.AcquireClientAsync<IAudioSeparator>(context.CancellationToken).ConfigureAwait(false);
                var progress = new Progress<double>(fraction => context.Report(fraction, "Separating"));
                var separated = await lease.Client.SeparateAsync(audio!, settings.Separation, progress, context.CancellationToken).ConfigureAwait(false);
                files = new Dictionary<string, byte[]>();
                stems = [];
                try
                {
                    foreach (var stem in separated)
                    {
                        byte[] stored = Services.Encoder.EncodeToArray(stem.Audio);
                        string file = $"stem-{stem.Name}.wav";
                        files[file] = stored;
                        stems.Add((stem.Name, file));
                    }
                }
                finally
                {
                    foreach (var stem in separated)
                    {
                        stem.Dispose();
                    }
                }

                metadata["stems"] = string.Join(", ", separated.Select(s => s.Name));
            }
            else if (mode == AudioMode.Codec)
            {
                using var lease = await model.AcquireClientAsync<IAudioCodec>(context.CancellationToken).ConfigureAwait(false);
                context.Report(null, "Encoding");
                using var codes = await lease.Client.EncodeAsync(audio!, settings.Codec, context.CancellationToken).ConfigureAwait(false);
                context.Report(null, "Decoding");
                using var decoded = await DecodeInVoiceAsync(lease.Client, codes, codecVoice, context.CancellationToken).ConfigureAwait(false);
                byte[] stored = Services.Encoder.EncodeToArray(decoded);
                files = new Dictionary<string, byte[]> { [AudioName] = stored };
                using var inputMono = audio!.ConvertTo(lease.Client.SampleRate, 1);
                using var outputMono = decoded.ToMono();
                var input = inputMono.Samples.Span;
                var output = outputMono.Samples.Span;
                double error2 = 0;
                double energy = 0;
                for (int i = 0; i < Math.Min(input.Length, output.Length); i++)
                {
                    double d = output[i] - input[i];
                    error2 += d * d;
                    energy += (double)input[i] * input[i];
                }

                metadata["codes"] = $"{codes.Codebooks} codebooks x {codes.Frames} frames";
                if (codecVoice is not null)
                {
                    metadata["voice"] = codecVoice;
                }

                metadata["bit rate"] = $"{codes.Codebooks * Math.Log2(lease.Client.CodebookSize) * lease.Client.FrameRate / 1000:0.0} kbps";
                metadata["error"] = $"{10 * Math.Log10(Math.Max(error2, 1e-20) / Math.Max(energy, 1e-20)):0.0} dB relative to the input";
            }
            else
            {
                using var lease = await model.AcquireClientAsync<IVoiceActivityDetector>(context.CancellationToken).ConfigureAwait(false);
                context.Report(null, "Listening");
                segments = [.. await lease.Client.DetectAsync(audio!, settings.VoiceActivity, context.CancellationToken).ConfigureAwait(false)];
                double speech = segments.Sum(s => s.Duration.TotalSeconds);
                metadata["segments"] = segments.Count.ToString(System.Globalization.CultureInfo.InvariantCulture);
                metadata["speech"] = $"{speech:0.0} s of {audio!.Duration.TotalSeconds:0.0} s";
                metadata["seconds"] = audio.Duration.TotalSeconds.ToString("0.###", System.Globalization.CultureInfo.InvariantCulture);
                files = new Dictionary<string, byte[]>
                {
                    [SegmentsName] = System.Text.Encoding.UTF8.GetBytes(string.Concat(segments.Select(s => FormattableString.Invariant($"{s.Start.TotalSeconds:0.000}\t{s.End.TotalSeconds:0.000}\n")))),
                };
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

        double elapsed = watch.Elapsed.TotalSeconds;
        metadata["time"] = $"{elapsed:0.0} s";
        var record = new RunRecord
        {
            Id = PageArchive.NewId(),
            Title = name,
            Model = model.Id,
            Outcome = outcome,
            Seconds = elapsed,
            Error = error,
            Input = mode == AudioMode.Music ? new Dictionary<string, string> { ["prompt"] = prompt, ["lyrics"] = lyrics, ["negative"] = negative } : new Dictionary<string, string> { ["file"] = name },
            Options = values,
            Metadata = metadata,
            Preview = string.Join(" · ", metadata.Select(pair => $"{pair.Key}: {pair.Value}")),
            Files = outcome == RunOutcome.Completed && files is not null ? [.. files.Keys] : [],
        };
        if (outcome != RunOutcome.Cancelled)
        {
            Services.Dispatcher.Post(() =>
            {
                Archive.Add(record, outcome == RunOutcome.Completed ? files : null);
                if (outcome != RunOutcome.Completed)
                {
                    return;
                }

                string summary = string.Join(" · ", metadata.Select(pair => $"{pair.Key}: {pair.Value}"));
                if (segments is not null)
                {
                    ShowSegments(segments.Select(s => (s.Start, s.End)).ToList(), audio!.Duration, summary);
                }
                else if (tags is not null)
                {
                    ShowTags(tags, summary);
                }
                else if (stems is not null)
                {
                    ShowStems([.. stems.Select(stem => (stem.Name, Archive.PathOf(record, stem.File)))], summary);
                }
                else if (musicFile is not null)
                {
                    ShowReconstruction(Archive.PathOf(record, musicFile), summary);
                }
                else
                {
                    ShowReconstruction(Archive.PathOf(record, AudioName), summary);
                }
            });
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

    private static List<(TimeSpan Start, TimeSpan End)> ParseSegments(IEnumerable<string> lines)
    {
        var result = new List<(TimeSpan, TimeSpan)>();
        foreach (string line in lines)
        {
            var parts = line.Split('\t');
            if (parts.Length == 2 && double.TryParse(parts[0], System.Globalization.CultureInfo.InvariantCulture, out double start) && double.TryParse(parts[1], System.Globalization.CultureInfo.InvariantCulture, out double end))
            {
                result.Add((TimeSpan.FromSeconds(start), TimeSpan.FromSeconds(end)));
            }
        }

        return result;
    }

    private static List<(string Label, double Score)> ParseTags(IEnumerable<string> lines)
    {
        var result = new List<(string, double)>();
        foreach (string line in lines)
        {
            var parts = line.Split('\t');
            if (parts.Length == 2 && double.TryParse(parts[1], System.Globalization.CultureInfo.InvariantCulture, out double score))
            {
                result.Add((parts[0], score));
            }
        }

        return result;
    }

    /// <summary>A language code as shown in the result: its English name and the code (<c>German (de)</c>), or the code alone when it has no known name.</summary>
    /// <param name="code">The ISO 639 code.</param>
    internal static string LanguageLabel(string code)
    {
        string name = SpeechLanguages.EnglishName(code);
        return string.Equals(name, code, StringComparison.OrdinalIgnoreCase) ? code : $"{name} ({code})";
    }

    private void ShowTags(IReadOnlyList<(string Label, double Score)> tags, string summary)
    {
        Tags.Clear();
        foreach (var (label, score) in tags)
        {
            Tags.Add(new TagScoreViewModel(label, score));
        }

        ResultSummary = summary;
        HasResult = true;
        OnPropertyChanged(nameof(HasReconstruction));
    }

    private void ShowStems(IReadOnlyList<(string Name, string Path)> stems, string summary)
    {
        ClearStems();
        foreach (var (stemName, path) in stems)
        {
            StemResults.Add(new StemViewModel(this, Services, stemName, path));
        }

        ResultSummary = summary;
        HasResult = true;
        OnPropertyChanged(nameof(HasReconstruction));
    }

    private void ShowSegments(IReadOnlyList<(TimeSpan Start, TimeSpan End)> segments, TimeSpan total, string summary)
    {
        Segments.Clear();
        foreach (var (start, end) in segments)
        {
            Segments.Add(new SpeechSegmentViewModel(new SpeechSegment((long)(start.TotalSeconds * 1000), (long)(end.TotalSeconds * 1000), 1000), total));
        }

        ResultSummary = summary;
        HasResult = true;
        OnPropertyChanged(nameof(HasReconstruction));
    }

    private void ShowReconstruction(string path, string summary)
    {
        _resultPath = path;
        ResultSummary = summary;
        HasResult = true;
        _ = ResultPlayer.LoadAsync(path);
        OnPropertyChanged(nameof(HasReconstruction));
    }

    private bool CanUseResult() => HasResult && (IsCodec || IsMusic);

    private void ClearStems()
    {
        foreach (var stem in StemResults)
        {
            stem.Player.Dispose();
        }

        StemResults.Clear();
    }

    /// <summary>Stops every player of the page.</summary>
    private void StopPlayback()
    {
        InputPlayer.Stop();
        ResultPlayer.Stop();
        foreach (var stem in StemResults)
        {
            stem.Player.Stop();
        }
    }

    /// <summary>Saves the reconstruction as a WAV file where the user chooses.</summary>
    [RelayCommand(CanExecute = nameof(CanUseResult))]
    private async Task SaveAsync()
    {
        if (_resultPath is { } path)
        {
            await SaveFileAsync(path, IsMusic ? MusicName : AudioName);
        }
    }

    /// <summary>Saves a stored file where the user chooses.</summary>
    /// <param name="path">The stored file.</param>
    /// <param name="suggestedName">The file name offered.</param>
    internal async Task SaveFileAsync(string path, string suggestedName)
    {
        if (File.Exists(path))
        {
            await Exporter.SaveAsync(Services.Platform, "Save audio", suggestedName, await File.ReadAllBytesAsync(path));
        }
    }

    /// <summary>Cancels the queued and running runs and stops playback.</summary>
    [RelayCommand]
    private void Cancel()
    {
        Queue.CancelAll();
        StopPlayback();
    }

    private const string LongAudioFirst = "first";
    private const string LongAudioAverage = "average";
    private const string LongAudioFusion = "fusion";

    private static readonly ParameterChoice[] s_longAudioModes =
    [
        new(LongAudioFirst, "First clip"), new(LongAudioAverage, "Average clips"), new(LongAudioFusion, "Fusion"),
    ];

    private static LongAudioMode ParseLongAudio(string value) => value switch
    {
        LongAudioAverage => LongAudioMode.Average,
        LongAudioFusion => LongAudioMode.Fusion,
        _ => LongAudioMode.First,
    };

    private static readonly ParameterChoice[] s_lyricLanguages =
    [
        new("", "Unknown"), new("en", "English"), new("zh", "Chinese"), new("ja", "Japanese"), new("ko", "Korean"), new("es", "Spanish"), new("fr", "French"),
        new("de", "German"), new("pt", "Portuguese"), new("ru", "Russian"), new("it", "Italian"), new("ar", "Arabic"), new("hi", "Hindi"), new("tr", "Turkish"),
        new("vi", "Vietnamese"), new("th", "Thai"), new("id", "Indonesian"), new("nl", "Dutch"), new("pl", "Polish"), new("uk", "Ukrainian"),
    ];

    private static ParameterPanelViewModel<AudioSettings> CreateParameters(StudioServices services)
    {
        ParameterViewModel[] parameters =
        [
            new NumberParameterViewModel("codebooks", "Codebooks", "How many residual quantizer stages to keep: more is a higher bit rate and a closer reconstruction.", 1, 32, 1, 8),
            new ChoiceParameterViewModel("codecvoice", "Voice", "The voice a codec that speaks in voices decodes in (MiniCPM-o 4.5's token2wav): its own voices and the voices saved from recordings.", [new("", "Default voice")]),
            new NumberParameterViewModel("topk", "Top results", "How many of the candidates are listed (0 for all).", 0, 50, 1, 5),
            new ChoiceParameterViewModel("longaudio", "Long audio", "What the model does with audio longer than its clip (CLAP: 10 s): tag the first clip, average the tags of all clips, or read the whole recording in one pass through the model's feature fusion (fusion models such as clap-htsat-fused; other models use the first clip).", s_longAudioModes),
            new NumberParameterViewModel("overlap", "Overlap", "The share of a segment that the next one repeats; the overlaps are cross-faded.", 0, 0.9, 0.05, 0.25),
            new NumberParameterViewModel("duration", "Duration (s)", "How long the music or sound is (MusicGen: up to 30 s; ACE-Step and Stable Audio: up to the model's limit, 47 s for Stable Audio Open).", 1, 240, 1, 10),
            new NumberParameterViewModel("musicsteps", "Steps", "Denoising steps of a diffusion audio model; 0 uses the model's own (8 for the distilled ACE-Step turbo, 100 for Stable Audio Open). More steps cost more time.", 0, 100, 1, 0),
            new NumberParameterViewModel("shift", "Shift", "Shifts the timestep schedule of a diffusion music model: larger values spend more steps at high noise; 0 uses the model's own.", 0, 10, 0.5, 0),
            new ChoiceParameterViewModel("musiclanguage", "Lyrics language", "The language the lyrics are sung in.", s_lyricLanguages),
            new NumberParameterViewModel("guidance", "Guidance", "Classifier-free guidance: how strongly the prompt steers the music (1 turns it off).", 1, 10, 0.5, 3),
            new BoolParameterViewModel("greedy", "Greedy", "Always take the most likely code: deterministic, but less varied music."),
            new NumberParameterViewModel("seed", "Seed", "Makes sampling reproducible; -1 picks a new one every time.", -1, 2147483647, 1, -1),
            new NumberParameterViewModel("temperature", "Temperature", "Higher values make the sampling more adventurous.", 0.1, 2, 0.05, 1),
            new NumberParameterViewModel("musictopk", "Top-k", "Sampling keeps this many of the most likely codes (0 for all).", 0, 2048, 10, 250),
            new NumberParameterViewModel("threshold", "Threshold", "A frame is speech when its probability is at least this.", 0.05, 0.95, 0.05, 0.5),
            new NumberParameterViewModel("minspeech", "Minimum speech (ms)", "Shorter segments are dropped.", 0, 2000, 10, 250),
            new NumberParameterViewModel("minsilence", "Minimum silence (ms)", "Silence this long ends a segment.", 0, 2000, 10, 100),
            new NumberParameterViewModel("pad", "Speech padding (ms)", "Every segment is extended by this much on both sides.", 0, 500, 10, 30),
        ];
        ParameterPreset[] presets =
        [
            new("Default", new() { ["codebooks"] = "8", ["threshold"] = "0.5", ["minspeech"] = "250", ["minsilence"] = "100", ["pad"] = "30" }, BuiltIn: true),
            new("Low bit rate", new() { ["codebooks"] = "2" }, BuiltIn: true),
            new("Sensitive", new() { ["threshold"] = "0.3", ["minspeech"] = "100", ["minsilence"] = "200" }, BuiltIn: true),
        ];
        return new ParameterPanelViewModel<AudioSettings>(services.Pages, "audio", parameters, panel => new AudioSettings(
            new AudioCodecOptions { Codebooks = panel.GetInt("codebooks") },
            new VoiceActivityDetectionOptions
            {
                Threshold = (float)panel.GetNumber("threshold"),
                MinSpeechDuration = TimeSpan.FromMilliseconds(panel.GetNumber("minspeech")),
                MinSilenceDuration = TimeSpan.FromMilliseconds(panel.GetNumber("minsilence")),
                SpeechPad = TimeSpan.FromMilliseconds(panel.GetNumber("pad")),
            },
            new AudioClassificationOptions { TopK = panel.GetInt("topk"), LongAudio = ParseLongAudio(panel.GetChoice("longaudio")) },
            new AudioSeparationOptions { Overlap = (float)panel.GetNumber("overlap") },
            new MusicGenerationRequest
            {
                Prompt = "",
                Duration = TimeSpan.FromSeconds(panel.GetNumber("duration")),
            },
            new MusicGenerationOptions
            {
                GuidanceScale = (float)panel.GetNumber("guidance"),
                Greedy = panel.GetBool("greedy"),
                Seed = panel.GetInt("seed") < 0 ? null : panel.GetInt("seed"),
                Temperature = (float)panel.GetNumber("temperature"),
                TopK = panel.GetInt("musictopk"),
            },
            new AudioGenerationRequest
            {
                Prompt = "",
                Duration = TimeSpan.FromSeconds(panel.GetNumber("duration")),
                Language = panel.GetChoice("musiclanguage") is { Length: > 0 } musicLanguage ? musicLanguage : null,
            },
            new AudioGenerationOptions
            {
                Seed = panel.GetInt("seed") < 0 ? null : panel.GetInt("seed"),
                Steps = panel.GetInt("musicsteps") is > 0 and var musicSteps ? musicSteps : null,
                Shift = panel.GetNumber("shift") > 0 ? (float)panel.GetNumber("shift") : null,
                GuidanceScale = panel.Parameters.First(candidate => candidate.Key == "guidance").IsVisibleNow ? (float)panel.GetNumber("guidance") : null,
            }), presets);
    }

    /// <summary>Runs a generation, reporting its steps, and returns its result (the caller disposes it).</summary>
    private static async Task<AudioGenerationResult> GenerateAsync(IAsyncEnumerable<AudioGenerationUpdate> updates, RunContext context)
    {
        AudioGenerationResult? result = null;
        await foreach (var update in updates.ConfigureAwait(false))
        {
            if (update.TotalSteps > 0)
            {
                context.Report((double)update.Step / update.TotalSteps, "Generating");
            }

            if (update.Result is { } final)
            {
                result?.Dispose();
                result = final;
                update.Preview?.Dispose();
            }
            else
            {
                update.Dispose();
            }
        }

        return result ?? throw new InvalidOperationException("The generation ended without a result.");
    }
}
