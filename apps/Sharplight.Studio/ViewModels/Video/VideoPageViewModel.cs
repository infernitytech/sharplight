using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.ImageGeneration;
using Sharplight.Models;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services;
using Sharplight.Studio.Services.Gallery;
using Sharplight.Studio.Services.Imaging;
using Sharplight.Studio.ViewModels.Gallery;
using Sharplight.Studio.Services.Pages;
using Sharplight.Studio.Services.Platform;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.ViewModels.Inference;
using Sharplight.Studio.ViewModels.Inference.Parameters;
using Sharplight.Video;
using Sharplight.VideoGeneration;
using Sharplight.Vision;

namespace Sharplight.Studio.ViewModels.Video;

/// <summary>
/// The Video page (kind <c>video-generation</c>): a prompt (and negative prompt, and for models that take them a start image, a last image
/// or reference media, <see cref="References"/>) goes to the chosen model's <see cref="IVideoGenerator"/>. What the page shows follows the
/// model's <see cref="VideoGenerationCapabilities"/>: MiniMax H3's first / last frame checkpoint shows the two keyframes, its reference
/// checkpoint the reference list, and both (guidance-distilled, with sound) a duration in seconds instead of frames, frame rate, guidance,
/// sampler and negative prompt. The streaming call reports the phases (prompt encoding, denoising steps, decoding);
/// previews and the decoded frames are shown as they arrive, then the finished video plays in the <see cref="Player"/> and can be
/// exported through the <see cref="VideoEncoderCatalog"/> with the format, codec and quality chosen in <see cref="Export"/> (MP4, WebM, MOV,
/// MKV through the bundled FFmpeg; GIF, APNG). A frame of an existing video can be the start image (<see cref="VideoDecoderCatalog"/>).
/// Built from the shared inference blocks.
/// </summary>
internal sealed partial class VideoPageViewModel : InferencePageViewModel
{
    private const string ParametersName = "parameters.json";
    private const string StillName = "first-frame.png";
    private const int PromptTitleLength = 70;
    private const int DefaultSizeMultiple = 16;
    private const int DefaultFrameStep = 4;

    /// <summary>The longest clip the duration slider offers.</summary>
    private const double MaxDurationSeconds = 15;

    /// <summary>How much more of a reference video than the generated length is decoded (the generator resamples it to its own frame rate).</summary>
    private const double ReferenceVideoMarginSeconds = 0.5;

    private static readonly ParameterChoice[] s_samplers = [new("", "Model default"), new(Samplers.UniPc, "UniPC"), new(Samplers.Euler, "Euler")];

    /// <summary>CogVideoX's own schedulers (its shifted zero-terminal-SNR schedule takes no other).</summary>
    private static readonly ParameterChoice[] s_cogVideoXSamplers =
        [new("", "Model default"), new(Samplers.CogVideoXDdim, "DDIM"), new(Samplers.CogVideoXDpm, "DPM-Solver (stochastic)")];

    private readonly VideoEncoderCatalog _encoders;
    private readonly VideoDecoderCatalog _decoders;
    private VideoGenerationCapabilities? _capabilities;

    /// <summary>The chosen model's length is set in seconds (a model with sound: its frame rate is fixed), not in frames and frames per second.</summary>
    private bool _usesDuration;
    private double _framesPerSecond = 16;

    /// <summary>The model whose defaults the panel was set to (they are applied once per model, not on every state change of it).</summary>
    private string? _defaultsOf;
    private VideoParametersFile? _last;
    private VideoGenerationResult? _result;

    /// <param name="services">The services.</param>
    /// <param name="navigator">Moves to the library and Discover.</param>
    /// <param name="encoders">The video encoders for export; null uses the ones of <c>AddSharplightVideo()</c>.</param>
    /// <param name="decoders">The video decoders for the start frame; null uses the one of <c>AddSharplightVideo()</c>.</param>
    public VideoPageViewModel(StudioServices services, INavigator navigator, VideoEncoderCatalog? encoders = null, VideoDecoderCatalog? decoders = null)
        : base(services, navigator, ModelKinds.VideoGeneration, "video", CreateParameters(services))
    {
        if (encoders is null || decoders is null)
        {
            ServiceProvider video = new ServiceCollection().AddSharplightVideo().BuildServiceProvider();
            encoders ??= video.GetRequiredService<VideoEncoderCatalog>();
            decoders ??= video.GetRequiredService<VideoDecoderCatalog>();
        }

        _encoders = encoders;
        _decoders = decoders;
        Export = new VideoExportViewModel(_encoders);
        Export.PropertyChanged += (_, args) =>
        {
            if (args.PropertyName == nameof(VideoExportViewModel.SelectedFormat))
            {
                ExportCommand.NotifyCanExecuteChanged();
            }
        };
        Source = new ImageInputViewModel(services.Platform, text => Notice = text, "Start image", "Optional: the first frame of the video (image to video). Drop a file here or choose one.");
        LastSource = new ImageInputViewModel(services.Platform, text => Notice = text, "Last image", "Optional: the last frame of the video (first and last frame). Drop a file here or choose one.");
        References = new VideoReferenceListViewModel(services.Platform, text => Notice = text, _decoders, services.Decoder);
        References.Changed += (_, _) =>
        {
            OnPropertyChanged(nameof(RunHint));
            RunCommand.NotifyCanExecuteChanged();
        };
        Number("duration").PropertyChanged += (_, args) =>
        {
            if (args.PropertyName == nameof(NumberParameterViewModel.Value))
            {
                ShowDuration();
            }
        };
        Player = new VideoPlayerViewModel(services.Player);
        Player.PropertyChanged += (_, args) =>
        {
            if (args.PropertyName == nameof(VideoPlayerViewModel.HasFrames))
            {
                OnPropertyChanged(nameof(ShowPlaceholder));
            }
        };
        _store = new ImageGalleryStore(services.Pages.GenerationsDirectory("videos"));
        Generations = new ImageGalleryViewModel(_store, services.Platform, services.Dispatcher, OpenStored, ReuseStored, "videos");
    }

    private readonly ImageGalleryStore _store;
    private bool _galleryLoaded;

    /// <summary>Every video ever generated (in the data folder of the storage mode): the first frame as its thumbnail, the video file and a JSON sidecar.</summary>
    public ImageGalleryViewModel Generations { get; }

    /// <inheritdoc/>
    public override Task ActivateAsync()
    {
        if (!_galleryLoaded)
        {
            _galleryLoaded = true;
            _ = Generations.LoadAsync();
        }

        return base.ActivateAsync();
    }

    /// <summary>
    /// Opens a stored video in the player: its first frame shows at once and the video file is decoded on a worker thread (frames and
    /// sound track), replacing the still when it is ready.
    /// </summary>
    private void OpenStored(GalleryItemViewModel item)
    {
        var entry = item.Entry;
        _ = Task.Run(async () =>
        {
            RgbImage frame;
            try
            {
                frame = ImageFiles.Decode(_store.ReadPng(entry));
            }
            catch (Exception error) when (error is IOException or UnauthorizedAccessException or InvalidDataException or NotSupportedException)
            {
                Services.Dispatcher.Post(() => Notice = "The video's first frame could not be read: " + error.Message);
                return;
            }

            string summary = $"{entry.Model} · size: {entry.Width} × {entry.Height} · frames: {entry.Frames} at {entry.FramesPerSecond.ToString("0.#", CultureInfo.InvariantCulture)} fps · seed: {entry.Seed} · {entry.Created.LocalDateTime:g}";
            bool hasFile = entry.Video.Length > 0 && File.Exists(_store.PathOfVideo(entry));
            Services.Dispatcher.Post(() =>
            {
                if (!ReferenceEquals(Generations.SelectedItem, item))
                {
                    return;
                }

                Notice = "";
                _result = null;
                OnPropertyChanged(nameof(HasResult));
                OnPropertyChanged(nameof(ResultHasAudio));
                ExportCommand.NotifyCanExecuteChanged();
                Player.Load([frame], entry.FramesPerSecond);
                StepText = hasFile ? "Loading the video…" : "";
                ResultSummary = summary + (hasFile ? "" : " · no video file (the first frame only)");
            });
            if (!hasFile || !_decoders.IsAvailable)
            {
                return;
            }

            VideoClip clip;
            try
            {
                clip = await _decoders.ReadClipAsync(_store.PathOfVideo(entry)).ConfigureAwait(false);
            }
            catch (Exception error) when (error is IOException or UnauthorizedAccessException or InvalidDataException or NotSupportedException or PlatformNotSupportedException)
            {
                Services.Dispatcher.Post(() =>
                {
                    if (ReferenceEquals(Generations.SelectedItem, item))
                    {
                        StepText = "";
                        Notice = "The video could not be read: " + error.Message;
                    }
                });
                return;
            }

            Services.Dispatcher.Post(() =>
            {
                if (!ReferenceEquals(Generations.SelectedItem, item))
                {
                    return;
                }

                StepText = "";
                Player.Load(clip.Frames, clip.FramesPerSecond, clip.Audio);
            });
        });
    }

    /// <summary>Fills the prompts, the seed and the parameter panel with a stored video's settings, and chooses its model when it is loaded.</summary>
    private void ReuseStored(GalleryEntry entry)
    {
        Panel.Apply(new Dictionary<string, string>(entry.Options) { ["seed"] = entry.Seed.ToString(CultureInfo.InvariantCulture) });
        Prompt = entry.Prompt;
        NegativePrompt = entry.NegativePrompt;
        if (Services.Runtime.LoadedModels.FirstOrDefault(model => model.Id == entry.Model && model.Kind == ModelKinds.VideoGeneration) is { } model)
        {
            SelectModel(model);
        }

        Notice = "";
    }

    /// <summary>Writes the video, its first frame and its sidecar into the gallery folder (on the worker thread); a full disk must not lose the result.</summary>
    private void StoreInGallery(VideoParametersFile file, GenerationPlan plan, byte[] firstFrame, (string Name, byte[] Bytes)? video, double seconds)
    {
        var entry = new GalleryEntry
        {
            Id = ImageGalleryStore.NewId(),
            Model = file.Model,
            Prompt = file.Prompt,
            NegativePrompt = file.NegativePrompt,
            Seed = file.Seed,
            Steps = plan.Options.Steps ?? 0,
            Guidance = plan.Options.GuidanceScale ?? 0,
            Width = file.Width,
            Height = file.Height,
            Frames = file.Frames,
            FramesPerSecond = file.FramesPerSecond,
            Sampler = plan.Options.Sampler ?? "",
            Seconds = Math.Round(seconds, 2),
            Options = new Dictionary<string, string>(file.Options),
        };
        try
        {
            string? extension = video is { } encoded ? Path.GetExtension(encoded.Name) : null;
            var stored = _store.Add(extension is null ? entry : entry with { Video = entry.Id + extension }, firstFrame, video?.Bytes);
            Services.Dispatcher.Post(() => Generations.Add(stored));
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            Services.Dispatcher.Post(() => Notice = "The video could not be added to the gallery: " + error.Message);
        }
    }

    /// <inheritdoc/>
    public override string Title => "Video";

    /// <inheritdoc/>
    public override string Icon => "IconVideo";

    /// <inheritdoc/>
    public override string KindNoun => "video generation";

    /// <summary>The typed parameter panel (maps to <see cref="VideoGenerationOptions"/>).</summary>
    public ParameterPanelViewModel<VideoGenerationOptions> Panel => (ParameterPanelViewModel<VideoGenerationOptions>)Parameters;

    /// <summary>The start image of an image-to-video run (used when the model <see cref="SupportsImage"/>).</summary>
    public ImageInputViewModel Source { get; }

    /// <summary>The last image of a first-and-last-frame run (used when the model <see cref="SupportsLastImage"/>).</summary>
    public ImageInputViewModel LastSource { get; }

    /// <summary>The reference media of a reference-to-video run (used when the model <see cref="SupportsReferences"/>).</summary>
    public VideoReferenceListViewModel References { get; }

    /// <summary>The playback of the frames shown.</summary>
    public VideoPlayerViewModel Player { get; }

    /// <summary>The export settings (format, codec, preset, quality).</summary>
    public VideoExportViewModel Export { get; }

    /// <summary>A start frame can be taken from a video file (the bundled decoder is available).</summary>
    public bool CanUseVideoFrames => _decoders.IsAvailable;

    /// <summary>What the video should show.</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(RunCommand))]
    [NotifyPropertyChangedFor(nameof(RunHint))]
    public partial string Prompt { get; set; } = "";

    /// <summary>What the video should not show.</summary>
    [ObservableProperty]
    public partial string NegativePrompt { get; set; } = "";

    /// <summary>The chosen model takes a start image (image to video).</summary>
    [ObservableProperty]
    public partial bool SupportsImage { get; private set; }

    /// <summary>The chosen model takes a last frame as well (first and last frame to video).</summary>
    [ObservableProperty]
    public partial bool SupportsLastImage { get; private set; }

    /// <summary>The chosen model takes reference pictures, videos and audio (reference to video).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(RunHint))]
    [NotifyCanExecuteChangedFor(nameof(RunCommand))]
    public partial bool SupportsReferences { get; private set; }

    /// <summary>The chosen model uses a negative prompt (not a guidance-distilled model).</summary>
    [ObservableProperty]
    public partial bool ShowNegativePrompt { get; private set; } = true;

    /// <summary>The chosen model generates a sound track with the video.</summary>
    [ObservableProperty]
    public partial bool GeneratesAudio { get; private set; }

    /// <summary>The shown result has a sound track (the export writes it into the formats that carry sound).</summary>
    public bool ResultHasAudio => _result?.Video.Audio is not null;

    /// <summary>The phase and step the run is at, or empty.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasStepText))]
    public partial string StepText { get; set; } = "";

    /// <summary>There is a progress text.</summary>
    public bool HasStepText => StepText.Length > 0;

    /// <summary>The settings and the time of the last result.</summary>
    [ObservableProperty]
    public partial string ResultSummary { get; set; } = "";

    /// <summary>The result of the last run (null before one and while the page shows a restored run).</summary>
    public VideoGenerationResult? Result => _result;

    /// <summary>The page is generating (a run is queued or running).</summary>
    public bool IsGenerating => Queue.IsBusy;

    /// <summary>A finished video can be exported.</summary>
    public bool HasResult => _result is not null;

    /// <summary>Nothing is shown yet.</summary>
    public bool ShowPlaceholder => !Player.HasFrames;

    /// <summary>Why <see cref="RunCommand"/> cannot run, for the hint under the button; empty when it can.</summary>
    public string RunHint => !HasModel ? "Load a video generation model first."
        : Prompt.Trim().Length == 0 ? "Type a prompt first."
        : SupportsReferences ? References.Problem
        : "";

    /// <summary>The latest reading of a model's defaults (for tests).</summary>
    internal Task ModelDefaults { get; private set; } = Task.CompletedTask;

    /// <summary>Rounds <paramref name="value"/> to the nearest multiple of <paramref name="multiple"/> (at least one multiple).</summary>
    /// <param name="value">A width or height.</param>
    /// <param name="multiple">The model's size multiple.</param>
    internal static int SnapSize(int value, int multiple) => Math.Max(multiple, (int)Math.Round(value / (double)multiple) * multiple);

    /// <summary>Rounds <paramref name="value"/> to the nearest frame count of the form <paramref name="frameBase"/> + k * <paramref name="step"/>.</summary>
    /// <param name="value">A frame count.</param>
    /// <param name="step">The model's frame step.</param>
    /// <param name="frameBase">The model's smallest frame count (1 for most models, 22 for MiniMax H3: 17n + 5 frames).</param>
    internal static int SnapFrames(int value, int step, int frameBase = 1) => frameBase + Math.Max(0, (int)Math.Round((value - frameBase) / (double)step)) * step;

    /// <summary>The frame count a duration maps to: the valid count nearest to <paramref name="seconds"/> at <paramref name="framesPerSecond"/>.</summary>
    /// <param name="seconds">The wanted duration.</param>
    /// <param name="framesPerSecond">The model's frame rate.</param>
    /// <param name="step">The model's frame step.</param>
    /// <param name="frameBase">The model's smallest frame count.</param>
    internal static int FramesOf(double seconds, double framesPerSecond, int step, int frameBase)
        => SnapFrames((int)Math.Round(seconds * framesPerSecond), step, frameBase);

    private NumberParameterViewModel Number(string key) => Panel.Parameters.OfType<NumberParameterViewModel>().First(parameter => parameter.Key == key);

    /// <summary>Writes under the duration slider which clip it gives: the frame count the model takes and its exact length.</summary>
    private void ShowDuration()
    {
        if (!_usesDuration || _capabilities is not { } capabilities)
        {
            return;
        }

        int frames = FramesOf(Number("duration").Value, _framesPerSecond, capabilities.FrameStep, capabilities.FrameBase);
        Number("duration").Hint = string.Create(CultureInfo.InvariantCulture,
            $"{frames} frames = {frames / _framesPerSecond:0.0} s at {_framesPerSecond:0.#} fps (the model takes {capabilities.FrameBase} + {capabilities.FrameStep}k frames; the nearest count is used).");
    }

    /// <inheritdoc/>
    protected override void OnModelChanged(ILoadedModel? model)
    {
        OnPropertyChanged(nameof(RunHint));
        RunCommand.NotifyCanExecuteChanged();
        if (model is { Kind: ModelKinds.VideoGeneration, State: ResidentState.Ready or ResidentState.Busy } && model.Id != _defaultsOf)
        {
            _defaultsOf = model.Id;
            ModelDefaults = ApplyModelDefaultsAsync(model);
        }
    }

    /// <summary>
    /// Sets size, frames, frame rate, steps, guidance and sampler to the model's defaults (Wan 2.1: 832 × 480, 81 frames at 16 fps,
    /// 50 steps), prefills the negative prompt when the model has a stock one, and shows the start image only when the model takes one.
    /// </summary>
    private async Task ApplyModelDefaultsAsync(ILoadedModel model)
    {
        VideoGenerationDefaults defaults;
        VideoGenerationCapabilities capabilities;
        try
        {
            using var lease = await model.AcquireClientAsync<IVideoGenerator>(CancellationToken.None).ConfigureAwait(false);
            defaults = lease.Client.Defaults;
            capabilities = lease.Client.Capabilities;
        }
        catch (Exception error) when (error is InvalidOperationException or NotSupportedException or ObjectDisposedException)
        {
            return;
        }

        Services.Dispatcher.Post(() =>
        {
            if (SelectedModel?.Id != model.Id)
            {
                return;
            }

            _capabilities = capabilities;
            bool cogVideoX = Samplers.CogVideoX.Contains(defaults.Sampler);
            Panel.Parameters.OfType<ChoiceParameterViewModel>().First(candidate => candidate.Key == "sampler")
                .SetChoices(cogVideoX ? s_cogVideoXSamplers : s_samplers);
            // A model with sound has one frame rate, so its length is a duration; a guidance-distilled model has neither guidance nor a
            // negative prompt, and a model with one sampler offers no choice.
            _usesDuration = capabilities.GeneratesAudio;
            _framesPerSecond = defaults.FramesPerSecond > 0 ? defaults.FramesPerSecond : 16;
            Panel.SetVisible("frames", !_usesDuration);
            Panel.SetVisible("fps", !_usesDuration);
            Panel.SetVisible("duration", _usesDuration);
            Panel.SetVisible("guidance", capabilities.UsesGuidance);
            Panel.SetVisible("sampler", !capabilities.FixedSampler);
            if (_usesDuration)
            {
                double shortest = Math.Ceiling(capabilities.FrameBase / _framesPerSecond);
                Number("duration").SetRange(shortest, Math.Max(shortest, MaxDurationSeconds), 0.5);
            }

            Panel.Apply(new Dictionary<string, string>
            {
                // In half seconds: MiniMax H3's 124 frames at 24 fps show as 5 s (and map back to 124 frames).
                ["duration"] = (Math.Round(defaults.Frames / _framesPerSecond * 2, MidpointRounding.AwayFromZero) / 2).ToString(CultureInfo.InvariantCulture),
                ["width"] = defaults.Width.ToString(CultureInfo.InvariantCulture),
                ["height"] = defaults.Height.ToString(CultureInfo.InvariantCulture),
                ["frames"] = defaults.Frames.ToString(CultureInfo.InvariantCulture),
                ["fps"] = defaults.FramesPerSecond.ToString(CultureInfo.InvariantCulture),
                ["steps"] = defaults.Steps.ToString(CultureInfo.InvariantCulture),
                ["guidance"] = defaults.GuidanceScale.ToString(CultureInfo.InvariantCulture),
                ["sampler"] = Samplers.Flow.Contains(defaults.Sampler) || cogVideoX ? defaults.Sampler : "",
            });
            SupportsImage = capabilities.SupportsImage;
            if (!capabilities.SupportsImage)
            {
                Source.Clear();
            }

            SupportsLastImage = capabilities.SupportsLastImage;
            if (!capabilities.SupportsLastImage)
            {
                LastSource.Clear();
            }

            Number("width").Hint = $"Pixels; rounded to a multiple of {capabilities.SizeMultiple}.";
            Number("height").Hint = Number("width").Hint;
            SupportsReferences = capabilities.MaxReferences > 0;
            References.SetLimits(capabilities);
            GeneratesAudio = capabilities.GeneratesAudio;
            ShowNegativePrompt = capabilities.UsesGuidance;
            ShowDuration();
            if (capabilities.UsesGuidance && !string.IsNullOrEmpty(defaults.NegativePrompt) && NegativePrompt.Length == 0)
            {
                NegativePrompt = defaults.NegativePrompt;
            }

            OnPropertyChanged(nameof(RunHint));
            RunCommand.NotifyCanExecuteChanged();
        });
    }

    /// <inheritdoc/>
    protected override void OnBusyChanged()
    {
        OnPropertyChanged(nameof(IsGenerating));
        RunCommand.NotifyCanExecuteChanged();
    }

    /// <inheritdoc/>
    protected override void Restore(RunRecord record)
    {
        string parametersPath = Archive.PathOf(record, ParametersName);
        if (!File.Exists(parametersPath))
        {
            Notice = "The stored video is gone.";
            return;
        }

        var file = PageJson.Read(parametersPath, StudioJsonContext.Default.VideoParametersFile);
        Notice = "";
        Panel.Apply(file.Options.Count > 0 ? file.Options : record.Options);
        Prompt = file.Prompt;
        NegativePrompt = file.NegativePrompt;
        _last = file;
        _result = null;
        OnPropertyChanged(nameof(HasResult));
        OnPropertyChanged(nameof(ResultHasAudio));
        ExportCommand.NotifyCanExecuteChanged();
        string stillPath = Archive.PathOf(record, StillName);
        if (File.Exists(stillPath))
        {
            Player.Load([ImageFiles.Decode(File.ReadAllBytes(stillPath))], file.FramesPerSecond);
        }
        else
        {
            Player.Clear();
        }

        StepText = "";
        ResultSummary = string.Join(" · ", record.Metadata.Select(pair => $"{pair.Key}: {pair.Value}"));
    }

    private bool CanRun() => HasModel && Prompt.Trim().Length > 0 && (!SupportsReferences || References.Problem.Length == 0);

    /// <summary>Generates the video with the chosen model and the current parameters.</summary>
    [RelayCommand(CanExecute = nameof(CanRun))]
    private void Run()
    {
        if (!SeedParser.TryRead(Panel.GetText("seed"), out long? seed))
        {
            Notice = "The seed must be a whole number (leave it empty for a random one).";
            return;
        }

        var model = SelectedModel!;
        var options = SnapToModel(Panel.Options);
        var values = Panel.Snapshot();
        values["width"] = options.Width!.Value.ToString(CultureInfo.InvariantCulture);
        values["height"] = options.Height!.Value.ToString(CultureInfo.InvariantCulture);
        values["frames"] = options.Frames!.Value.ToString(CultureInfo.InvariantCulture);
        var image = SupportsImage ? Source.Image : null;
        var lastImage = SupportsLastImage ? LastSource.Image : null;
        if (lastImage is not null && image is null && _capabilities is { SupportsLastImageAlone: false })
        {
            Notice = "This model takes a last image only together with a start image.";
            return;
        }

        // The pictures and sounds are the list's own (decoded when they were added); a video is read when the run starts.
        IReadOnlyList<ReferencePlan> references = SupportsReferences
            ? [.. References.Items.Select(item => new ReferencePlan(item.Kind, item.Path, item.Image, item.Audio))]
            : [];
        var plan = new GenerationPlan(Prompt.Trim(), ShowNegativePrompt ? NegativePrompt.Trim() : "", options, seed, image, lastImage, values, Panel.GetBool("preview"), references);
        string title = plan.Prompt.Length > PromptTitleLength ? plan.Prompt[..PromptTitleLength] + "…" : plan.Prompt;
        Panel.Persist();
        Notice = "";
        StepText = "";
        Player.Clear();
        Queue.Enqueue(title, model.Id, context => GenerateAsync(model, plan, title, context));
        OnPropertyChanged(nameof(IsGenerating));
        RunCommand.NotifyCanExecuteChanged();
    }

    /// <summary>
    /// The options with width and height on the model's size multiple and the frame count on frame base + k * frame step (from the duration
    /// for a model with sound, which also keeps its own frame rate); guidance and sampler are left to a model that takes none.
    /// </summary>
    private VideoGenerationOptions SnapToModel(VideoGenerationOptions options)
    {
        int multiple = _capabilities?.SizeMultiple ?? DefaultSizeMultiple;
        int step = _capabilities?.FrameStep ?? DefaultFrameStep;
        int frameBase = _capabilities?.FrameBase ?? 1;
        return options with
        {
            Width = SnapSize(options.Width ?? DefaultSizeMultiple, multiple),
            Height = SnapSize(options.Height ?? DefaultSizeMultiple, multiple),
            Frames = _usesDuration ? FramesOf(Panel.GetNumber("duration"), _framesPerSecond, step, frameBase) : SnapFrames(options.Frames ?? 1, step, frameBase),
            FramesPerSecond = _usesDuration ? null : options.FramesPerSecond,
            GuidanceScale = _capabilities is { UsesGuidance: false } ? null : options.GuidanceScale,
            Sampler = _capabilities is { FixedSampler: true } ? null : options.Sampler,
        };
    }

    private async Task GenerateAsync(ILoadedModel model, GenerationPlan plan, string title, RunContext context)
    {
        var watch = Stopwatch.StartNew();
        VideoGenerationResult? result = null;
        var received = new List<RgbImage>();
        RunOutcome outcome = RunOutcome.Completed;
        string? error = null;
        var clips = new List<VideoClip>();
        try
        {
            context.Report(null, "Loading the model");
            using var lease = await model.AcquireClientAsync<IVideoGenerator>(context.CancellationToken).ConfigureAwait(false);
            var request = new VideoGenerationRequest
            {
                Prompt = plan.Prompt,
                NegativePrompt = plan.NegativePrompt.Length > 0 ? plan.NegativePrompt : null,
                Image = plan.Image,
                LastImage = plan.LastImage,
                References = await ReadReferencesAsync(plan, clips, context).ConfigureAwait(false),
            };
            var options = plan.Options with { Seed = plan.Seed, PreviewInterval = plan.Preview ? Math.Max(1, (plan.Options.Steps ?? 20) / 5) : 0 };
            context.Report(0, "Starting");
            await foreach (var update in lease.Client.GenerateStreamingAsync(request, options, context.CancellationToken).ConfigureAwait(false))
            {
                ShowProgress(context, update, received, plan.Options.Frames ?? 0);
                result = update.Result ?? result;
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
            // The reference videos were read for this run only.
            foreach (VideoClip clip in clips)
            {
                clip.Audio?.Dispose();
                clip.Dispose();
            }
        }

        double seconds = watch.Elapsed.TotalSeconds;
        if (outcome == RunOutcome.Completed && result is null)
        {
            outcome = RunOutcome.Failed;
            error = "The model returned no video.";
        }

        if (outcome != RunOutcome.Completed)
        {
            Services.Dispatcher.Post(() =>
            {
                Player.Clear();
                StepText = "";
            });
            if (outcome == RunOutcome.Failed)
            {
                Services.Dispatcher.Post(() => Notice = error!);
                Archived(NewRecord(title, model, plan, outcome, seconds, error, null, [], []));
                throw new InvalidOperationException(error);
            }

            throw new OperationCanceledException(context.CancellationToken);
        }

        await FinishAsync(model, plan, title, result!, seconds, context.CancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// The request's references in list order. A reference video is decoded here, on the run's thread: only as much of it as the generated
    /// clip is long (the generator cuts it to that length anyway), with its sound track; <paramref name="clips"/> receives the clips to
    /// dispose after the run.
    /// </summary>
    private async Task<IReadOnlyList<VideoReference>> ReadReferencesAsync(GenerationPlan plan, List<VideoClip> clips, RunContext context)
    {
        if (plan.References.Count == 0)
        {
            return [];
        }

        var references = new List<VideoReference>(plan.References.Count);
        double seconds = (plan.Options.Frames ?? 0) / _framesPerSecond;
        foreach (ReferencePlan reference in plan.References)
        {
            switch (reference.Kind)
            {
                case VideoReferenceKind.Image:
                    references.Add(VideoReference.FromImage(reference.Image!));
                    break;
                case VideoReferenceKind.Audio:
                    references.Add(VideoReference.FromAudio(reference.Audio!));
                    break;
                default:
                    context.Report(null, $"Reading {Path.GetFileName(reference.Path)}");
                    var range = new VideoDecodeOptions { Duration = seconds > 0 ? TimeSpan.FromSeconds(seconds + ReferenceVideoMarginSeconds) : null };
                    VideoClip clip = await _decoders.ReadClipAsync(reference.Path, range, context.CancellationToken).ConfigureAwait(false);
                    clips.Add(clip);
                    references.Add(VideoReference.FromVideo(clip));
                    break;
            }
        }

        return references;
    }

    private void ShowProgress(RunContext context, VideoGenerationUpdate update, List<RgbImage> received, int requestedFrames)
    {
        string text;
        double? fraction;
        switch (update.Phase)
        {
            case VideoGenerationPhase.Conditioning:
                text = "Encoding the prompt";
                fraction = 0.02;
                break;
            case VideoGenerationPhase.Denoising:
                text = $"Denoising: step {update.Step} of {update.TotalSteps}";
                fraction = update.TotalSteps > 0 ? 0.05 + 0.85 * update.Step / update.TotalSteps : null;
                break;
            case VideoGenerationPhase.Decoding:
                text = $"Decoding: {received.Count + (update.Preview?.Frames.Count ?? 0)} frames";
                fraction = requestedFrames > 0 ? 0.9 + 0.1 * Math.Min(1, (received.Count + (update.Preview?.Frames.Count ?? 0)) / (double)requestedFrames) : null;
                break;
            default:
                text = "Done";
                fraction = 1;
                break;
        }

        context.Report(fraction, text);
        RgbImage[]? shown = null;
        if (update is { Phase: VideoGenerationPhase.Decoding, Preview: { } decoded })
        {
            // While decoding, the updates carry the final frames, chunk after chunk.
            received.AddRange(decoded.Frames);
            shown = [.. received];
        }
        else if (update.Preview is { } preview && received.Count == 0)
        {
            shown = [.. preview.Frames];
        }

        Services.Dispatcher.Post(() =>
        {
            StepText = text;
            if (shown is not null)
            {
                Player.Follow(shown);
            }
        });
    }

    private async Task FinishAsync(ILoadedModel model, GenerationPlan plan, string title, VideoGenerationResult finished, double seconds, CancellationToken cancellationToken)
    {
        var video = finished.Video;
        var first = video.Frames[0];
        var file = new VideoParametersFile
        {
            Model = model.Id,
            Prompt = plan.Prompt,
            NegativePrompt = plan.NegativePrompt,
            Seed = finished.Seed,
            Width = first.Width,
            Height = first.Height,
            Frames = video.Frames.Count,
            FramesPerSecond = video.FramesPerSecond,
            ImageToVideo = plan.Image is not null,
            References = [.. plan.References.Select(reference => Path.GetFileName(reference.Path))],
            HasAudio = video.Audio is not null,
            Options = new Dictionary<string, string>(plan.Values) { ["seed"] = finished.Seed.ToString(CultureInfo.InvariantCulture) },
        };
        var metadata = new Dictionary<string, string>
        {
            ["size"] = $"{first.Width} × {first.Height}",
            ["frames"] = $"{file.Frames} at {file.FramesPerSecond.ToString("0.#", CultureInfo.InvariantCulture)} fps",
            ["steps"] = (plan.Options.Steps ?? 0).ToString(CultureInfo.InvariantCulture),
            ["seed"] = file.Seed.ToString(CultureInfo.InvariantCulture),
            ["time"] = $"{seconds:0.0} s",
        };
        if (plan.References.Count > 0)
        {
            metadata["mode"] = "reference to video";
            metadata["references"] = string.Join(", ", file.References);
        }
        else if (plan.Image is not null && plan.LastImage is not null)
        {
            metadata["mode"] = "first and last frame";
        }
        else if (plan.LastImage is not null)
        {
            metadata["mode"] = "last frame";
        }
        else if (file.ImageToVideo)
        {
            metadata["mode"] = "image to video";
        }

        if (video.Audio is { } sound)
        {
            metadata["sound"] = $"{(sound.Channels == 2 ? "stereo" : sound.Channels == 1 ? "mono" : sound.Channels + " channels")}, {sound.SampleRate / 1000.0:0.#} kHz";
        }

        string summary = string.Join(" · ", metadata.Select(pair => $"{pair.Key}: {pair.Value}"));
        Services.Dispatcher.Post(() =>
        {
            _last = file;
            _result = finished;
            Player.Load(video.Frames, video.FramesPerSecond, video.Audio);
            StepText = "";
            ResultSummary = summary;
            OnPropertyChanged(nameof(Result));
            OnPropertyChanged(nameof(HasResult));
            OnPropertyChanged(nameof(ResultHasAudio));
            ExportCommand.NotifyCanExecuteChanged();
        });

        var files = new Dictionary<string, byte[]>
        {
            [StillName] = ImageFiles.ToPng(first),
            [ParametersName] = JsonSerializer.SerializeToUtf8Bytes(file, StudioJsonContext.Default.VideoParametersFile),
        };
        if (await TryEncodeAsync(finished, cancellationToken).ConfigureAwait(false) is { } encoded)
        {
            files[encoded.Name] = encoded.Bytes;
        }

        StoreInGallery(file, plan, files[StillName], files.Keys.FirstOrDefault(name => name.StartsWith("video.", StringComparison.Ordinal)) is { } name ? (name, files[name]) : null, seconds);
        Archived(NewRecord(title, model, plan, RunOutcome.Completed, seconds, null, file, [.. files.Keys], metadata), files);
    }

    /// <summary>The video as a file for the history (WebM, else GIF), or null when no encoder produced one.</summary>
    private async Task<(string Name, byte[] Bytes)?> TryEncodeAsync(VideoGenerationResult result, CancellationToken cancellationToken)
    {
        foreach (string format in new[] { VideoFormats.WebM, VideoFormats.Gif })
        {
            if (!_encoders.TryFind(format, out var encoder))
            {
                continue;
            }

            try
            {
                using var stream = new MemoryStream();
                await encoder.EncodeAsync(result.Video, stream, null, cancellationToken).ConfigureAwait(false);
                return ($"video.{encoder.FileExtensions[0].TrimStart('.')}", stream.ToArray());
            }
            catch (Exception error) when (error is NotSupportedException or IOException or PlatformNotSupportedException or ArgumentException)
            {
                continue;
            }
        }

        return null;
    }

    private RunRecord NewRecord(string title, ILoadedModel model, GenerationPlan plan, RunOutcome outcome, double seconds, string? error, VideoParametersFile? file,
        List<string> fileNames, Dictionary<string, string> metadata)
    {
        var input = new Dictionary<string, string> { ["prompt"] = plan.Prompt };
        if (plan.NegativePrompt.Length > 0)
        {
            input["negative prompt"] = plan.NegativePrompt;
        }

        if (plan.Image is not null)
        {
            input["start image"] = $"{plan.Image.Width} × {plan.Image.Height}";
        }

        if (plan.LastImage is not null)
        {
            input["last image"] = $"{plan.LastImage.Width} × {plan.LastImage.Height}";
        }

        if (plan.References.Count > 0)
        {
            input["references"] = string.Join(", ", plan.References.Select(reference => Path.GetFileName(reference.Path)));
        }

        return new RunRecord
        {
            Id = PageArchive.NewId(),
            Title = title,
            Model = model.Id,
            Outcome = outcome,
            Seconds = seconds,
            Error = error,
            Input = input,
            Options = file?.Options ?? plan.Values,
            Metadata = metadata,
            Preview = plan.NegativePrompt.Length > 0 ? $"Without: {plan.NegativePrompt}" : null,
            Files = fileNames,
        };
    }

    /// <summary>Puts the last result's seed into the parameters, so the next run starts from the same noise.</summary>
    [RelayCommand]
    private void ReuseSeed()
    {
        if (_last is { } file)
        {
            Panel.Parameters.OfType<TextParameterViewModel>().First(parameter => parameter.Key == "seed").Value = file.Seed.ToString(CultureInfo.InvariantCulture);
        }
    }

    /// <summary>Takes the prompt and negative prompt of the shown result back into the boxes.</summary>
    [RelayCommand]
    private void ReusePrompt()
    {
        if (_last is { } file)
        {
            Prompt = file.Prompt;
            NegativePrompt = file.NegativePrompt;
        }
    }

    /// <summary>Cancels the queued and running generations.</summary>
    [RelayCommand]
    private void Cancel() => Queue.CancelAll();

    private bool CanExport() => HasResult && Export.SelectedFormat is { IsAvailable: true };

    /// <summary>Asks where to save the video and writes it with the format, codec and quality of <see cref="Export"/>.</summary>
    [RelayCommand(CanExecute = nameof(CanExport))]
    private async Task ExportAsync()
    {
        if (Export.SelectedFormat is not { } format || _result is null)
        {
            return;
        }

        var filter = new FileFilter(format.Label, [$"*{format.Extension}"]);
        if (await Services.Platform.PickSaveFileAsync("Export video", $"sharplight-{_result.Seed}{format.Extension}", filter) is { } path)
        {
            await ExportToAsync(path, Export.ToOptions());
        }
    }

    /// <summary>Encodes the shown video to <paramref name="path"/> (the format follows the extension) off the UI thread.</summary>
    /// <param name="path">The file to write.</param>
    /// <param name="options">The codec and quality settings, or null for the format's defaults.</param>
    internal async Task ExportToAsync(string path, VideoEncodeOptions? options = null)
    {
        if (_result is not { } result)
        {
            return;
        }

        try
        {
            var clip = result.Video;
            await Task.Run(() => _encoders.SaveAsync(clip, path, options)).ConfigureAwait(true);
            Notice = "";
            StepText = $"Saved {Path.GetFileName(path)}";
        }
        catch (Exception failure) when (failure is NotSupportedException or IOException or PlatformNotSupportedException or UnauthorizedAccessException or ArgumentException or InvalidOperationException)
        {
            Notice = $"The video could not be exported: {failure.Message}";
        }
    }

    /// <summary>Lets the user pick a video and takes its first or last frame as the start image.</summary>
    /// <param name="which"><c>first</c> or <c>last</c>.</param>
    [RelayCommand]
    private async Task PickStartFrameAsync(string? which)
    {
        var filter = new FileFilter("Videos", [.. _decoders.FileExtensions.Select(extension => $"*{extension}")]);
        IReadOnlyList<string> files = await Services.Platform.PickFilesAsync("Start from a video", [filter], allowMultiple: false);
        if (files.Count == 1)
        {
            await UseVideoFrameAsync(files[0], which == "first");
        }
    }

    /// <summary>Decodes the first or last frame of <paramref name="path"/> (off the UI thread) into <see cref="Source"/>.</summary>
    /// <param name="path">The video file.</param>
    /// <param name="first">The first frame instead of the last one (the last continues the video).</param>
    internal async Task UseVideoFrameAsync(string path, bool first)
    {
        if (!_decoders.TryFind(out IVideoDecoder? decoder))
        {
            Notice = "Videos cannot be read: the bundled FFmpeg libraries are missing from this installation.";
            return;
        }

        try
        {
            RgbImage frame = await Task.Run(() => ReadFrameAsync(decoder, path, first)).ConfigureAwait(true);
            Source.Set(frame, $"{Path.GetFileName(path)} ({(first ? "first" : "last")} frame)");
        }
        catch (Exception failure) when (failure is InvalidDataException or IOException or PlatformNotSupportedException or UnauthorizedAccessException)
        {
            Notice = $"{Path.GetFileName(path)} cannot be read: {failure.Message}";
        }
    }

    private static async Task<RgbImage> ReadFrameAsync(IVideoDecoder decoder, string path, bool first)
    {
        VideoInfo info = await decoder.ProbeAsync(path).ConfigureAwait(false);
        double frameSeconds = info.FramesPerSecond > 0 ? 1 / info.FramesPerSecond : 0.1;
        TimeSpan start = first ? TimeSpan.Zero : TimeSpan.FromSeconds(Math.Max(0, info.Duration.TotalSeconds - 4 * frameSeconds));
        VideoFrame? last = null;
        await foreach (VideoFrame frame in decoder.ReadFramesAsync(path, new VideoDecodeOptions { Start = start, MaxFrames = first ? 1 : null }).ConfigureAwait(false))
        {
            // Only the last frame is kept: the others go back to the decoder's pool (#1514).
            last?.Dispose();
            last = frame;
        }

        return last?.DetachImage() ?? throw new InvalidDataException("The video has no frames.");
    }

    private static ParameterPanelViewModel<VideoGenerationOptions> CreateParameters(StudioServices services)
    {
        ParameterViewModel[] parameters =
        [
            new NumberParameterViewModel("width", "Width", "Pixels; rounded to the model's size multiple (16 for Wan 2.1, 32 for Wan 2.2 TI2V).", 16, 1920, 16, 512),
            new NumberParameterViewModel("height", "Height", "Pixels; rounded to the model's size multiple.", 16, 1920, 16, 320),
            new NumberParameterViewModel("duration", "Duration (seconds)", "The length of the video; the model's nearest frame count is used.", 1, MaxDurationSeconds, 0.5, 5) { IsVisibleNow = false },
            new NumberParameterViewModel("frames", "Frames", "Number of frames; rounded to 1 + 4k (other counts are rounded down by the model).", 1, 161, 4, 33),
            new NumberParameterViewModel("fps", "Frames per second", "Playback speed of the result.", 1, 60, 1, 16),
            new NumberParameterViewModel("steps", "Steps", "Denoising steps: more are slower and finer.", 1, 100, 1, 30),
            new NumberParameterViewModel("guidance", "Guidance", "How closely the video follows the prompt (classifier-free guidance).", 0, 20, 0.5, 5),
            new ChoiceParameterViewModel("sampler", "Sampler", "The scheduler that steps the noise away.", s_samplers),
            new TextParameterViewModel("seed", "Seed", "Empty picks a random seed; a number repeats the video.", "Random"),
            new BoolParameterViewModel("preview", "Live preview", "Show the video taking shape while it is generated.", defaultValue: true),
        ];
        return new ParameterPanelViewModel<VideoGenerationOptions>(services.Pages, "video", parameters, panel => new VideoGenerationOptions
        {
            Width = panel.GetInt("width"),
            Height = panel.GetInt("height"),
            Frames = panel.GetInt("frames"),
            FramesPerSecond = panel.GetNumber("fps"),
            Steps = panel.GetInt("steps"),
            GuidanceScale = (float)panel.GetNumber("guidance"),
            Sampler = panel.GetChoice("sampler") is { Length: > 0 } sampler ? sampler : null,
        });
    }

    /// <summary>Everything one run needs, read from the page when it starts.</summary>
    private sealed record GenerationPlan(string Prompt, string NegativePrompt, VideoGenerationOptions Options, long? Seed, RgbImage? Image, RgbImage? LastImage,
        Dictionary<string, string> Values, bool Preview, IReadOnlyList<ReferencePlan> References);

    /// <summary>One reference of a run: a picture or a sound as the list holds it, or a video's file.</summary>
    private sealed record ReferencePlan(VideoReferenceKind Kind, string Path, RgbImage? Image, Sharplight.Audio.AudioBuffer? Audio);
}
