using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.Studio.Controls;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services;
using Sharplight.Studio.Services.Imaging;
using Sharplight.Studio.Services.Pages;
using Sharplight.Studio.Services.Platform;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.ViewModels.Inference;
using Sharplight.Studio.ViewModels.Inference.Parameters;
using Sharplight.ThreeD;
using Sharplight.Vision;

namespace Sharplight.Studio.ViewModels.ThreeD;

/// <summary>
/// The 3D page (kind <c>3d-generation</c>): an image (and, for models that take one, a prompt) goes to the model's <see cref="IMeshGenerator"/>, and the mesh or
/// point cloud it returns is shown in an orbit viewer (<see cref="MeshViewer"/>) and exported as glTF, OBJ or PLY. Built from the shared inference blocks (picker,
/// parameters, queue, history, outputs); every run keeps <c>mesh.ply</c> (restored by the history), <c>mesh.glb</c> and a <c>preview.png</c> for the gallery.
/// With <c>Remove background</c> on and a resident matting model (BiRefNet / RMBG-2.0, kind <c>image-segmentation-semantic</c>) chosen in
/// <see cref="BackgroundModels"/>, the page runs that model first and hands its matte to the generator (<see cref="MeshGenerationView.ForegroundAlpha"/>);
/// the run then also keeps the cut-out as <c>cutout.png</c>. An input file that is already cut out (an RGBA PNG / WebP whose alpha is not all-opaque,
/// <see cref="ImageInputViewModel.Alpha"/>) is its own matte: with <c>Remove background</c> on its alpha goes to the generator and no background model runs,
/// as TripoSR's <c>run.py</c> skips rembg for such files. Without either the generator's own (heuristic) background removal applies.
/// Multi-view reconstruction models (VGGT, <see cref="MeshGenerationCapabilities.MaxImages"/> &gt; 1) take further views of the scene (<see cref="ExtraViews"/>, added
/// with <c>Add views…</c> or dropped one by one): the main image is the first view and sets the world frame, and their settings (confidence share, point
/// source, fit) replace the mesh settings; the point cloud they return is shown like a mesh. Multi-view shape models (Hunyuan3D-2mv: a triangle mesh, no
/// <see cref="ISceneReconstructor"/>) take the further views as the object's other sides in the order front (the main image), left, back, right
/// (<see cref="MeshGenerationView.Side"/>), keep the mesh settings and use each view file's own transparency as its cut-out
/// (<see cref="MeshGenerationView.ForegroundAlpha"/>); the background model is for single-image runs.
/// Reconstruction models with a tracking head (VGGT, <see cref="MeshGenerationCapabilities.MaxTrackQueries"/> &gt; 0) also follow points: the user clicks them on the
/// first view (<see cref="PlaceTrackPoint"/>, or a grid), the run sends them as <see cref="MeshGenerationRequest.TrackQueries"/> through
/// <see cref="ISceneReconstructor.ReconstructAsync"/>, and every view shows where each point landed (<see cref="TrackViews"/>: faded where the model thinks
/// it hidden, dashed where it is unsure); the viewer marks the points in the scene (<see cref="SceneMarkers"/>).
/// </summary>
internal sealed partial class ThreeDPageViewModel : InferencePageViewModel
{
    /// <summary>The stored mesh a run is restored from.</summary>
    internal const string PlyName = "mesh.ply";

    /// <summary>The stored mesh in binary glTF.</summary>
    internal const string GlbName = "mesh.glb";

    /// <summary>The gallery thumbnail.</summary>
    internal const string PreviewName = "preview.png";

    /// <summary>The cut-out the background model made (RGBA), when one ran.</summary>
    internal const string CutoutName = "cutout.png";

    /// <summary>The run's <c>background</c> metadata when the input file's own alpha was the matte.</summary>
    internal const string FileAlphaNote = "file alpha";

    private const int PreviewSize = 320;
    private static readonly string[] s_diffusionKeys = ["steps", "guidance", "seed"];

    // The page's defaults, for models that give none of their own (<see cref="MeshGenerationDefaults"/> …).
    private const int DefaultSteps = 30;
    private const double DefaultGuidance = 5;
    private const int DefaultResolution = 256;
    private const int MinSteps = 1;
    private const int MaxSteps = 100;
    private const double MinGuidance = 1;
    private const double MaxGuidance = 15;

    private static readonly ParameterChoice[] s_resolutionChoices =
        [new("128", "Low (128)"), new("256", "Medium (256)"), new("384", "High (384)"), new("512", "Very high (512)")];
    private static readonly string[] s_meshKeys = ["resolution", "background", "foreground"];
    private static readonly string[] s_reconstructionKeys = ["confidence", "points", "fit"];

    private static readonly int[] s_trackGridSides = [3, 4, 6, 8, 12, 16];

    private MeshGenerationCapabilities? _capabilities;
    private readonly List<Vector2> _trackQueries = [];
    private ImageInput? _trackImage;   // the first view the queries were placed on

    /// <param name="services">The services.</param>
    /// <param name="navigator">Moves to the library and Discover.</param>
    public ThreeDPageViewModel(StudioServices services, INavigator navigator)
        : base(services, navigator, ModelKinds.ThreeDGeneration, "3d", CreateParameters(services))
    {
        Source = new ImageInputViewModel(services.Platform, text => Notice = text, "Image",
            "Drop a picture of one object here or choose a file (PNG, JPEG, WebP, BMP, GIF). A plain background works best.", OnSourceChanged);
        foreach (string key in s_diffusionKeys.Concat(s_reconstructionKeys))
        {
            Panel.SetVisible(key, false);   // shown once a probed model says it denoises / reconstructs from views
        }

        ExtraViews.CollectionChanged += (_, _) =>
        {
            OnPropertyChanged(nameof(ViewsSummary));
            OnInputChanged();
        };

        BackgroundModels = new ModelPickerViewModel(services, ModelKinds.SemanticSegmentation);
        BackgroundModels.PropertyChanged += (_, args) =>
        {
            if (args.PropertyName == nameof(ModelPickerViewModel.HasModels))
            {
                OnPropertyChanged(nameof(CanUseBackgroundModel));
            }
        };
    }

    /// <inheritdoc/>
    public override string Title => "3D";

    /// <inheritdoc/>
    public override string Icon => "IconCube";

    /// <inheritdoc/>
    public override string KindNoun => "3D generation";

    /// <summary>The typed parameter panel (maps to <see cref="MeshGenerationOptions"/>).</summary>
    public ParameterPanelViewModel<MeshGenerationOptions> Panel => (ParameterPanelViewModel<MeshGenerationOptions>)Parameters;

    /// <summary>The input image.</summary>
    public ImageInputViewModel Source { get; }

    /// <summary>
    /// The resident per-pixel segmentation models and the chosen one, which cuts the object out before the generator runs (used when
    /// <see cref="UseBackgroundModel"/> and <c>Remove background</c> are on). Only matting models (BiRefNet, RMBG-2.0) return a matte; for others the
    /// generator's own background removal applies.
    /// </summary>
    public ModelPickerViewModel BackgroundModels { get; }

    /// <summary>Cut the object out with the chosen background model instead of the generator's own background removal.</summary>
    [ObservableProperty]
    public partial bool UseBackgroundModel { get; set; } = true;

    /// <summary>
    /// A background model is resident, the chosen 3D model takes an image (and is not a multi-view reconstruction model, which keeps the whole scene) and the
    /// input is not already cut out (<see cref="UsesFileAlpha"/>).
    /// </summary>
    public bool CanUseBackgroundModel => BackgroundModels.HasModels && AcceptsImage && !AcceptsViews && !Source.HasAlpha;

    /// <summary>
    /// The chosen model reconstructs a scene from its views (VGGT: an <see cref="ISceneReconstructor"/> or a point cloud) rather than building one object
    /// from views of its sides (Hunyuan3D-2mv).
    /// </summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(UsesFileAlpha))]
    [NotifyPropertyChangedFor(nameof(ViewsSummary))]
    [NotifyPropertyChangedFor(nameof(CanTrack))]
    public partial bool ReconstructsScene { get; set; }

    /// <summary>The further views of a multi-view request (after <see cref="Source"/>, the first view); a view whose image is removed leaves the list.</summary>
    public ObservableCollection<ImageInputViewModel> ExtraViews { get; } = [];

    /// <summary>The most views the chosen model takes (1 until a probe says more).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(AcceptsViews))]
    [NotifyPropertyChangedFor(nameof(CanUseBackgroundModel))]
    [NotifyPropertyChangedFor(nameof(UsesFileAlpha))]
    [NotifyPropertyChangedFor(nameof(ViewsSummary))]
    public partial int MaxImages { get; set; } = 1;

    /// <summary>The most points the chosen model tracks in one request (0: it does not track, or is not probed yet).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CanTrack))]
    [NotifyPropertyChangedFor(nameof(TrackHint))]
    public partial int MaxTrackQueries { get; set; }

    /// <summary>The chosen model follows points across the views and the first view has an image, so points can be placed on it.</summary>
    public bool CanTrack => ReconstructsScene && MaxTrackQueries > 0 && Source.HasImage;

    /// <summary>The points to track, in pixels of the first view's image (the first pixel's centre at 0).</summary>
    public IReadOnlyList<Vector2> TrackQueries => _trackQueries;

    /// <summary>The track points drawn on the first view.</summary>
    [ObservableProperty]
    public partial IReadOnlyList<TrackMarker> QueryMarkers { get; private set; } = [];

    /// <summary>Cells per side of the grid <see cref="TrackGridCommand"/> places.</summary>
    [ObservableProperty]
    public partial int TrackGridSide { get; set; } = 4;

    /// <summary>The grid sizes offered.</summary>
    public IReadOnlyList<int> TrackGridSides => s_trackGridSides;

    /// <summary>What the track points do, or what is missing.</summary>
    public string TrackHint => MaxTrackQueries <= 0 ? ""
        : _trackQueries.Count == 0 ? "Click points on the first view to follow them into the other views (right-click removes one), or place a grid."
        : !ExtraViews.Any(v => v.HasImage) ? string.Create(CultureInfo.InvariantCulture, $"{_trackQueries.Count} points. Add further views: the points are tracked into them.")
        : string.Create(CultureInfo.InvariantCulture, $"{_trackQueries.Count} of up to {MaxTrackQueries} points, tracked into the other views on Generate.");

    /// <summary>The last run's tracks: every view with the points where the model followed them to (empty when it tracked none).</summary>
    public ObservableCollection<TrackViewViewModel> TrackViews { get; } = [];

    /// <summary>The last run tracked points.</summary>
    public bool HasTracks => TrackViews.Count > 0;

    /// <summary>The tracked points in the scene, drawn over the shown object, or null.</summary>
    [ObservableProperty]
    public partial IReadOnlyList<MeshMarker>? SceneMarkers { get; private set; }

    /// <summary>The chosen model takes several views (of a scene, or of an object's sides: <see cref="ReconstructsScene"/>).</summary>
    public bool AcceptsViews => MaxImages > 1;

    /// <summary>How many views the request has and may have.</summary>
    public string ViewsSummary => ReconstructsScene
        ? string.Create(CultureInfo.InvariantCulture,
            $"Views: {ViewCount} of up to {MaxImages}. The first image sets the world frame; photos of the same scene from different viewpoints work best.")
        : string.Create(CultureInfo.InvariantCulture, $"Views: {ViewCount} of up to {MaxImages}, in the order {SideOrder}: the main image is the front, each further view the object turned a quarter further. Cut-outs (transparent PNGs) work best.");

    // The sides a multi-view shape model takes, in order ("front, left, back, right").
    private string SideOrder => string.Join(", ", Enum.GetNames<ObjectSide>().Take(MaxImages).Select(n => n.ToLowerInvariant()));

    /// <summary>The input file has its own transparency, which becomes the object's matte when <c>Remove background</c> is on.</summary>
    public bool UsesFileAlpha => AcceptsImage && (!AcceptsViews || !ReconstructsScene) && Source.HasAlpha;

    /// <summary>The prompt, for models that take one.</summary>
    [ObservableProperty]
    public partial string Prompt { get; set; } = "";

    /// <summary>The chosen model takes a prompt (known once it has been probed).</summary>
    [ObservableProperty]
    public partial bool AcceptsPrompt { get; set; }

    /// <summary>The chosen model needs an image (true until a probe says otherwise).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CanUseBackgroundModel))]
    [NotifyPropertyChangedFor(nameof(UsesFileAlpha))]
    public partial bool AcceptsImage { get; set; } = true;

    /// <summary>What the chosen model produces, once known.</summary>
    [ObservableProperty]
    public partial string ModelInfo { get; set; } = "";

    /// <summary>
    /// The engine runs models of this kind (<see cref="ModelKindCatalog"/>). While it does not, the page says so: the library does not load 3D models and Discover marks
    /// them unsupported.
    /// </summary>
    public bool IsKindSupported => ModelKindCatalog.For(ModelKinds.ThreeDGeneration).Runnable;

    /// <summary>The engine cannot run 3D models yet.</summary>
    public bool IsKindPlanned => !IsKindSupported;

    /// <summary>The page is generating (a run is queued or running).</summary>
    public bool IsGenerating => Queue.IsBusy;

    /// <summary>The object shown in the viewer, or null.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasResult))]
    public partial Mesh3D? Mesh { get; private set; }

    /// <summary>There is an object to show.</summary>
    public bool HasResult => Mesh is not null;

    /// <summary>Vertices, triangles and size of the shown object.</summary>
    [ObservableProperty]
    public partial string ResultSummary { get; private set; } = "";

    /// <summary>The name exports start from (the input file's name without extension).</summary>
    [ObservableProperty]
    public partial string ResultName { get; private set; } = "";

    /// <summary>Why <see cref="RunCommand"/> cannot run, for the hint under the button; empty when it can.</summary>
    public string RunHint => !HasModel ? "Load a 3D model first."
        : NeedsImage && !Source.HasImage ? "Choose an image first."
        : NeedsPrompt && Prompt.Trim().Length == 0 ? "Write a prompt first."
        : AcceptsViews && ViewCount > MaxImages ? string.Create(CultureInfo.InvariantCulture, $"The model takes at most {MaxImages} views.")
        : "";

    /// <summary>The views a run would send (the main image and the further views that have one).</summary>
    private int ViewCount => (Source.HasImage ? 1 : 0) + ExtraViews.Count(v => v.HasImage);

    /// <summary>The task that reads the chosen model's capabilities (completed when there is none to read).</summary>
    internal Task ModelProbe { get; private set; } = Task.CompletedTask;

    /// <summary>The model takes an image and no prompt, so the image is required.</summary>
    private bool NeedsImage => AcceptsImage && !AcceptsPrompt;

    /// <summary>The model takes only a prompt.</summary>
    private bool NeedsPrompt => AcceptsPrompt && !AcceptsImage;

    /// <inheritdoc/>
    public override Task ActivateAsync()
    {
        BackgroundModels.Refresh();
        return base.ActivateAsync();
    }

    /// <inheritdoc/>
    protected override void OnModelChanged(ILoadedModel? model)
    {
        _capabilities = null;
        ModelInfo = "";
        AcceptsImage = true;
        AcceptsPrompt = false;
        MaxImages = 1;
        ReconstructsScene = false;
        MaxTrackQueries = 0;
        foreach (string key in s_diffusionKeys.Concat(s_reconstructionKeys))
        {
            Panel.SetVisible(key, false);   // until the probe says the model denoises / reconstructs from views
        }

        foreach (string key in s_meshKeys)
        {
            Panel.SetVisible(key, true);
        }

        ModelProbe = model is { State: ResidentState.Ready } ? ProbeAsync(model) : Task.CompletedTask;
        OnInputChanged();
    }

    /// <inheritdoc/>
    protected override void OnModelStateChanged(ILoadedModel model)
    {
        if (_capabilities is null && model.State == ResidentState.Ready && ModelProbe.IsCompleted)
        {
            ModelProbe = ProbeAsync(model);
        }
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
        string path = Archive.PathOf(record, PlyName);
        if (!File.Exists(path))
        {
            Notice = "The stored object is gone.";
            return;
        }

        try
        {
            var mesh = MeshFiles.ReadPly(File.ReadAllBytes(path));
            Panel.Apply(record.Options);
            if (record.Input.TryGetValue("prompt", out var prompt))
            {
                Prompt = prompt;
            }

            Show(mesh, record.Input.TryGetValue("image", out var image) ? Path.GetFileNameWithoutExtension(image.Split(", ")[0]) : "object");
        }
        catch (Exception error) when (error is IOException or InvalidDataException)
        {
            Notice = $"The stored object cannot be read: {error.Message}";
        }
    }

    partial void OnPromptChanged(string value) => OnInputChanged();

    // A new first view invalidates the points placed on the old one.
    private void OnSourceChanged()
    {
        if (!ReferenceEquals(Source.Image, _trackImage) && _trackQueries.Count > 0)
        {
            SetTrackQueries([]);
        }

        OnInputChanged();
    }

    private void OnInputChanged()
    {
        OnPropertyChanged(nameof(CanTrack));
        OnPropertyChanged(nameof(TrackHint));
        OnPropertyChanged(nameof(ViewsSummary));
        OnPropertyChanged(nameof(CanUseBackgroundModel));
        OnPropertyChanged(nameof(UsesFileAlpha));
        OnPropertyChanged(nameof(RunHint));
        RunCommand.NotifyCanExecuteChanged();
    }

    private bool CanRun() => RunHint.Length == 0;

    /// <summary>Reads what the model takes and produces, shows the prompt box for models that take one and hides the diffusion settings of the others.</summary>
    private async Task ProbeAsync(ILoadedModel model)
    {
        try
        {
            using var lease = await model.AcquireClientAsync<IMeshGenerator>(CancellationToken.None).ConfigureAwait(false);
            var capabilities = lease.Client.Capabilities;
            bool reconstructs = lease.Client is ISceneReconstructor || capabilities.Output == MeshOutputKind.PointCloud;
            Services.Dispatcher.Post(() =>
            {
                if (!ReferenceEquals(model, SelectedModel))
                {
                    return;
                }

                _capabilities = capabilities;
                AcceptsImage = capabilities.SupportsImage;
                AcceptsPrompt = capabilities.SupportsPrompt;
                MaxImages = Math.Max(1, capabilities.MaxImages);
                ReconstructsScene = AcceptsViews && reconstructs;
                MaxTrackQueries = ReconstructsScene && lease.Client is ISceneReconstructor ? Math.Max(0, capabilities.MaxTrackQueries) : 0;
                foreach (string key in s_diffusionKeys)
                {
                    Panel.SetVisible(key, capabilities.SupportsDenoising);
                }

                foreach (string key in s_meshKeys)
                {
                    Panel.SetVisible(key, !ReconstructsScene);
                }

                foreach (string key in s_reconstructionKeys)
                {
                    Panel.SetVisible(key, ReconstructsScene);
                }

                string input = (capabilities.SupportsImage, capabilities.SupportsPrompt) switch
                {
                    (true, true) => "image and prompt",
                    (false, true) => "prompt",
                    _ when capabilities.MaxImages > 1 && !ReconstructsScene => string.Create(CultureInfo.InvariantCulture, $"1 to {capabilities.MaxImages} views of an object"),
                    _ when capabilities.MaxImages > 1 => string.Create(CultureInfo.InvariantCulture, $"1 to {capabilities.MaxImages} views"),
                    _ => "image",
                };
                ModelInfo = $"{input} to {(capabilities.Output == MeshOutputKind.PointCloud ? "point cloud" : "mesh")}";
                ApplyModelDefaults(lease.Client.Defaults);
                OnInputChanged();
            });
        }
        catch (Exception error) when (error is not OutOfMemoryException)
        {
            Services.Dispatcher.Post(() => ModelInfo = "");
        }
    }

    /// <summary>
    /// Takes the model's own steps, guidance and grid resolution (<see cref="MeshGenerationDefaults.Steps"/> …, the page's defaults where it gives none) as
    /// the defaults of the parameters and fits the built-in presets to them. A value still at the old default follows; a value the user changed stays.
    /// </summary>
    private void ApplyModelDefaults(MeshGenerationDefaults defaults)
    {
        var (steps, guidance, resolution) = ModelDefaults(defaults);
        var detail = Panel.Parameters.OfType<ChoiceParameterViewModel>().Single(parameter => parameter.Key == "resolution");
        string detailValue = resolution.ToString(CultureInfo.InvariantCulture);
        // The fixed grids plus the model's own when it is not one of them; a grid an earlier model added stays while the user keeps it chosen.
        detail.SetChoices(Grids(detail.Choices.Select(choice => choice.Value).Append(detailValue)));
        Panel.SetDefault("steps", steps.ToString(CultureInfo.InvariantCulture));
        Panel.SetDefault("guidance", guidance.ToString("R", CultureInfo.InvariantCulture));
        Panel.SetDefault("resolution", detailValue);
        detail.SetChoices(Grids([detailValue, detail.Value]));
        Panel.SetBuiltInPresets(Presets(steps, guidance, resolution, detail.Choices));
    }

    /// <summary>The page's grids plus <paramref name="extra"/> ones (labelled as the model's), coarsest first.</summary>
    private static ParameterChoice[] Grids(IEnumerable<string> extra)
        => [.. s_resolutionChoices
            .Concat(extra.Distinct().Where(value => s_resolutionChoices.All(choice => choice.Value != value)).Select(value => new ParameterChoice(value, $"Model ({value})")))
            .OrderBy(choice => int.Parse(choice.Value, CultureInfo.InvariantCulture))];

    /// <summary>The steps, guidance and grid resolution a model asks for, the page's defaults where it gives none (clamped to the ranges of the parameters).</summary>
    internal static (int Steps, double Guidance, int Resolution) ModelDefaults(MeshGenerationDefaults defaults)
        => (Math.Clamp(defaults.Steps ?? DefaultSteps, MinSteps, MaxSteps),
            Math.Clamp(defaults.GuidanceScale is { } g && float.IsFinite(g) ? Math.Round(g * 2) / 2 : DefaultGuidance, MinGuidance, MaxGuidance),
            defaults.Resolution is > 0 and var r ? r : DefaultResolution);

    /// <summary>Draft, Default and Fine around the model's defaults: half and 5/3 of its steps, the next coarser and finer grid.</summary>
    private static ParameterPreset[] Presets(int steps, double guidance, int resolution, IReadOnlyList<ParameterChoice> resolutions)
    {
        int at = resolutions.Select(choice => choice.Value).ToList().IndexOf(resolution.ToString(CultureInfo.InvariantCulture));
        string Grid(int index) => resolutions[Math.Clamp(index, 0, resolutions.Count - 1)].Value;
        string g = guidance.ToString("R", CultureInfo.InvariantCulture);
        string Steps(double factor) => Math.Clamp((int)Math.Round(steps * factor, MidpointRounding.AwayFromZero), MinSteps, MaxSteps).ToString(CultureInfo.InvariantCulture);
        return
        [
            new("Draft", new() { ["resolution"] = Grid(at - 1), ["steps"] = Steps(0.5), ["guidance"] = g }, BuiltIn: true),
            new("Default", new() { ["resolution"] = Grid(at), ["steps"] = Steps(1), ["guidance"] = g }, BuiltIn: true),
            new("Fine", new() { ["resolution"] = Grid(at + 1), ["steps"] = Steps(5.0 / 3), ["guidance"] = g }, BuiltIn: true),
        ];
    }

    /// <summary>Generates the object of the current input with the chosen model and the current parameters.</summary>
    [RelayCommand(CanExecute = nameof(CanRun))]
    private void Run()
    {
        var model = SelectedModel!;
        var image = AcceptsImage ? Source.Image : null;
        string prompt = AcceptsPrompt ? Prompt.Trim() : "";
        var options = Panel.Options;
        var values = Panel.Snapshot();
        string name = image is not null && Source.Name.Length > 0 ? Path.GetFileNameWithoutExtension(Source.Name) : prompt.Length > 0 ? Shorten(prompt) : "object";
        string title = image is not null ? Source.Name : Shorten(prompt);
        var input = new Dictionary<string, string>();
        if (image is not null)
        {
            input["image"] = Source.Name;
        }

        if (prompt.Length > 0)
        {
            input["prompt"] = prompt;
        }

        // A file that is already cut out is its own matte (TripoSR's run.py skips rembg for RGBA input): it wins over the background model.
        byte[]? fileAlpha = image is not null && options.RemoveBackground == true ? Source.Alpha : null;
        var remover = image is not null && fileAlpha is null && options.RemoveBackground == true && UseBackgroundModel && CanUseBackgroundModel
            ? BackgroundModels.SelectedModel?.Model : null;
        if (remover is not null)
        {
            input["background model"] = remover.Id;
        }

        Panel.Persist();
        Notice = "";
        var request = new MeshGenerationRequest
        {
            Views = image is null ? [] : [new MeshGenerationView(image, fileAlpha)],
            Prompt = prompt.Length > 0 ? prompt : null,
        };
        TrackViewSource[]? trackViews = null;
        if (image is not null && AcceptsViews)
        {
            var extra = ExtraViews.Where(v => v.Image is not null).ToList();
            if (extra.Count > 0)
            {
                if (ReconstructsScene)
                {
                    request = request with { Views = [new MeshGenerationView(image), .. extra.Select(v => new MeshGenerationView(v.Image!))] };
                }
                else
                {
                    // The object's sides in order, each view's own transparency as its cut-out.
                    bool cutOut = options.RemoveBackground == true;
                    request = request with
                    {
                        Views =
                        [
                            new MeshGenerationView(image, cutOut ? fileAlpha : null, ObjectSide.Front),
                            .. extra.Select((v, i) => new MeshGenerationView(v.Image!, cutOut ? v.Alpha : null, (ObjectSide)(i + 1))),
                        ],
                    };
                }

                if (ReconstructsScene && MaxTrackQueries > 0 && _trackQueries.Count > 0)
                {
                    request = request with { TrackQueries = [.. _trackQueries.Take(MaxTrackQueries)] };
                    input["track points"] = Math.Min(_trackQueries.Count, MaxTrackQueries).ToString(CultureInfo.InvariantCulture);
                    trackViews = [new(string.Create(CultureInfo.InvariantCulture, $"View 1 · {Source.Name}"), Source.Preview, image.Width, image.Height),
                        .. extra.Select((v, i) => new TrackViewSource(string.Create(CultureInfo.InvariantCulture, $"View {i + 2} · {v.Name}"), v.Preview,
                            v.Image!.Width, v.Image.Height))];
                }

                input["views"] = (extra.Count + 1).ToString(CultureInfo.InvariantCulture);
                input["image"] = string.Join(", ", new[] { Source.Name }.Concat(extra.Select(v => v.Name)));
                title = string.Create(CultureInfo.InvariantCulture, $"{Source.Name} + {extra.Count} views");
            }
        }

        Queue.Enqueue(title, model.Id, context => GenerateAsync(model, remover, request, options, values, input, name, title, trackViews, context));
        OnPropertyChanged(nameof(IsGenerating));
        RunCommand.NotifyCanExecuteChanged();
    }

    private async Task GenerateAsync(ILoadedModel model, ILoadedModel? remover, MeshGenerationRequest request, MeshGenerationOptions options,
        Dictionary<string, string> values, Dictionary<string, string> input, string name, string title, TrackViewSource[]? trackViews, RunContext context)
    {
        TrackViewViewModel[]? tracked = null;
        IReadOnlyList<MeshMarker>? sceneMarkers = null;
        var watch = Stopwatch.StartNew();
        Mesh3D? mesh = null;
        RunOutcome outcome = RunOutcome.Completed;
        string? error = null;
        string? backgroundNote = null;
        byte[]? cutout = null;
        try
        {
            if (request.Views is [{ ForegroundAlpha.IsEmpty: false } cutView])
            {
                backgroundNote = FileAlphaNote;
                cutout = PngCodec.EncodeRgba(cutView.Image, cutView.ForegroundAlpha.ToArray(), System.IO.Compression.CompressionLevel.Fastest);
            }
            else if (remover is not null && request.Views is [{ } single])
            {
                context.Report(null, "Removing the background");
                (request, cutout, backgroundNote) = await RemoveBackgroundAsync(remover, request, single.Image, context.CancellationToken).ConfigureAwait(false);
            }

            context.Report(null, "Loading the model");
            using var lease = await model.AcquireClientAsync<IMeshGenerator>(context.CancellationToken).ConfigureAwait(false);
            context.Report(0, "Generating");
            var progress = new Progress<double>(share => context.Report(share, "Generating"));
            if (trackViews is not null && request.TrackQueries is { Count: > 0 } && lease.Client is ISceneReconstructor reconstructor)
            {
                // The tracks come with the reconstruction (VGGT's tracking head); the point cloud is the same GenerateAsync returns.
                var scene = await reconstructor.ReconstructAsync(request, options.Reconstruction, progress, context.CancellationToken).ConfigureAwait(false);
                mesh = scene.PointCloud.WithNormals();
                if (scene.Tracks is { } tracks)
                {
                    tracked = [.. tracks.Take(trackViews.Length).Select((track, v) => new TrackViewViewModel(trackViews[v].Title, trackViews[v].Preview,
                        trackViews[v].Width, trackViews[v].Height, TrackDrawing.Markers(track), TrackDrawing.Summarize(track)))];
                    sceneMarkers = TrackDrawing.ScenePoints(scene, options.Reconstruction?.PointSource ?? ReconstructionPointSource.DepthAndCameras);
                }
            }
            else
            {
                mesh = (await lease.Client.GenerateAsync(request, options, progress, context.CancellationToken).ConfigureAwait(false)).Mesh.WithNormals();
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
        if (backgroundNote is not null)
        {
            metadata["background"] = backgroundNote;
        }

        Dictionary<string, byte[]>? files = null;
        if (mesh is not null)
        {
            metadata["vertices"] = mesh.VertexCount.ToString("N0", CultureInfo.InvariantCulture);
            if (mesh.TriangleCount > 0)
            {
                metadata["triangles"] = mesh.TriangleCount.ToString("N0", CultureInfo.InvariantCulture);
            }

            files = new Dictionary<string, byte[]>
            {
                [PreviewName] = RenderPreview(mesh),
                [GlbName] = Export(mesh, MeshFiles.WriteGlb),
                [PlyName] = Export(mesh, MeshFiles.WritePly),
            };
            if (cutout is not null)
            {
                files[CutoutName] = cutout;
            }

            if (tracked is not null)
            {
                metadata["tracked"] = string.Join(" · ", tracked.Skip(1).Select((view, i) => string.Create(CultureInfo.InvariantCulture, $"view {i + 2}: {view.Summary}")));
            }

            var shown = mesh;
            Services.Dispatcher.Post(() => Show(shown, name, tracked, sceneMarkers));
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
            Preview = mesh is null ? null : Describe(mesh),
            Files = files is null ? [] : cutout is null ? [PreviewName, GlbName, PlyName] : [PreviewName, GlbName, PlyName, CutoutName],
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

    /// <summary>
    /// Runs the background model on the request's image and returns the request with its matte as <see cref="MeshGenerationView.ForegroundAlpha"/>, the
    /// cut-out as an RGBA PNG and a note for the run's metadata. A model that gives no matte (a semantic segmenter such as SegFormer) or fails leaves the
    /// request as it is, so the generator's own background removal applies; the note says why.
    /// </summary>
    private async Task<(MeshGenerationRequest Request, byte[]? Cutout, string Note)> RemoveBackgroundAsync(ILoadedModel remover, MeshGenerationRequest request,
        ImageInput image, CancellationToken cancellationToken)
    {
        SemanticSegmentationResult result;
        try
        {
            using var lease = await remover.AcquireClientAsync<ISemanticSegmenter>(cancellationToken).ConfigureAwait(false);
            result = await lease.Client.SegmentAsync(image, cancellationToken: cancellationToken).ConfigureAwait(false);
        }
        catch (Exception failure) when (failure is not (OperationCanceledException or OutOfMemoryException))
        {
            string message = $"{remover.Id} failed ({failure.GetBaseException().Message}); the model's own background removal was used.";
            Services.Dispatcher.Post(() => Notice = message);
            return (request, null, $"built-in ({remover.Id} failed)");
        }

        if (result.Alpha.IsEmpty || result.Width != image.Width || result.Height != image.Height)
        {
            string message = $"{remover.Id} gives no matte (only matting models such as BiRefNet or RMBG-2.0 do); the model's own background removal was used.";
            Services.Dispatcher.Post(() => Notice = message);
            return (request, null, $"built-in ({remover.Id} gives no matte)");
        }

        var matte = result.Alpha.Span;
        var alpha = new byte[matte.Length];
        for (int i = 0; i < alpha.Length; i++)
        {
            alpha[i] = (byte)Math.Clamp((matte[i] * 255f) + 0.5f, 0, 255);
        }

        return (request with { Views = [request.Views[0] with { ForegroundAlpha = alpha }] }, PngCodec.EncodeRgba(image, alpha, System.IO.Compression.CompressionLevel.Fastest), remover.Id);
    }

    /// <summary>Shows <paramref name="mesh"/> in the viewer, with the run's tracks when it has any.</summary>
    /// <param name="mesh">The object.</param>
    /// <param name="name">The name exports start from.</param>
    /// <param name="tracks">Every view with its tracked points, or null.</param>
    /// <param name="markers">The tracked points in the scene, or null.</param>
    internal void Show(Mesh3D mesh, string name, IReadOnlyList<TrackViewViewModel>? tracks = null, IReadOnlyList<MeshMarker>? markers = null)
    {
        Mesh = mesh;
        SceneMarkers = markers is { Count: > 0 } ? markers : null;
        ResultName = name;
        ResultSummary = Describe(mesh);
        TrackViews.Clear();
        foreach (var view in tracks ?? [])
        {
            TrackViews.Add(view);
        }

        OnPropertyChanged(nameof(HasTracks));
    }

    /// <summary>
    /// Adds a track point at (<paramref name="x"/>, <paramref name="y"/>) of the first view (fractions of its width and height), or with
    /// <paramref name="remove"/> removes the point nearest to it (within 4 % of the image's larger side).
    /// </summary>
    /// <param name="x">The position across, 0 to 1.</param>
    /// <param name="y">The position down, 0 to 1.</param>
    /// <param name="remove">Remove the nearest point instead.</param>
    internal void PlaceTrackPoint(double x, double y, bool remove)
    {
        if (!CanTrack || Source.Image is not { } image)
        {
            return;
        }

        var at = new Vector2((float)((Math.Clamp(x, 0, 1) * image.Width) - 0.5), (float)((Math.Clamp(y, 0, 1) * image.Height) - 0.5));
        var points = _trackQueries.ToList();
        if (remove)
        {
            float reach = 0.04f * Math.Max(image.Width, image.Height);
            int nearest = -1;
            for (int i = 0; i < points.Count; i++)
            {
                if (Vector2.Distance(points[i], at) <= reach && (nearest < 0 || Vector2.Distance(points[i], at) < Vector2.Distance(points[nearest], at)))
                {
                    nearest = i;
                }
            }

            if (nearest < 0)
            {
                return;
            }

            points.RemoveAt(nearest);
        }
        else
        {
            if (points.Count >= MaxTrackQueries)
            {
                Notice = string.Create(CultureInfo.InvariantCulture, $"The model tracks at most {MaxTrackQueries} points.");
                return;
            }

            points.Add(at);
        }

        SetTrackQueries(points);
    }

    /// <summary>Replaces the track points by a grid of <see cref="TrackGridSide"/> × <see cref="TrackGridSide"/> points spread over the first view.</summary>
    [RelayCommand]
    private void TrackGrid()
    {
        if (CanTrack && Source.Image is { } image)
        {
            SetTrackQueries([.. TrackDrawing.Grid(image.Width, image.Height, TrackGridSide).Take(MaxTrackQueries)]);
        }
    }

    /// <summary>Removes every track point.</summary>
    [RelayCommand]
    private void ClearTrackPoints() => SetTrackQueries([]);

    private void SetTrackQueries(IReadOnlyList<Vector2> points)
    {
        _trackQueries.Clear();
        _trackQueries.AddRange(points);
        _trackImage = points.Count > 0 ? Source.Image : null;
        QueryMarkers = TrackDrawing.QueryMarkers(_trackQueries);
        OnPropertyChanged(nameof(TrackQueries));
        OnPropertyChanged(nameof(TrackHint));
    }

    /// <summary>One line about the object: <c>12,345 vertices · 24,000 triangles · 1.02 × 0.98 × 0.61</c>.</summary>
    /// <param name="mesh">The object.</param>
    internal static string Describe(Mesh3D mesh)
    {
        var culture = CultureInfo.InvariantCulture;
        var (min, max) = mesh.GetBounds();
        var size = max - min;
        string shape = mesh.TriangleCount > 0
            ? string.Create(culture, $"{mesh.VertexCount:N0} vertices · {mesh.TriangleCount:N0} triangles")
            : string.Create(culture, $"{mesh.VertexCount:N0} points");
        return shape + string.Create(culture, $" · {size.X:0.##} × {size.Y:0.##} × {size.Z:0.##}") + (mesh.Colors.IsEmpty ? "" : " · vertex colours");
    }

    /// <summary>The gallery thumbnail: the default view of the object as a PNG.</summary>
    /// <param name="mesh">The object.</param>
    internal static byte[] RenderPreview(Mesh3D mesh)
    {
        var pixels = new uint[PreviewSize * PreviewSize];
        new MeshRasterizer(mesh).Render(pixels, PreviewSize, PreviewSize, (float)(MeshViewer.DefaultYaw * Math.PI / 180), (float)(MeshViewer.DefaultPitch * Math.PI / 180), 1,
            0xFF20232Bu);
        var rgb = new byte[PreviewSize * PreviewSize * 3];
        for (int i = 0; i < pixels.Length; i++)
        {
            rgb[3 * i] = (byte)(pixels[i] >> 16);
            rgb[(3 * i) + 1] = (byte)(pixels[i] >> 8);
            rgb[(3 * i) + 2] = (byte)pixels[i];
        }

        return ImageFiles.ToPng(new ImageInput(PreviewSize, PreviewSize, rgb));
    }

    private static string Shorten(string text) => text.Length <= 40 ? text : text[..40].TrimEnd() + "…";

    /// <summary>Saves the shown object as binary glTF where the user chooses.</summary>
    [RelayCommand]
    private Task ExportGlbAsync() => ExportAsync("glb", mesh => Export(mesh, MeshFiles.WriteGlb));

    /// <summary>Saves the shown object as Wavefront OBJ where the user chooses.</summary>
    [RelayCommand]
    private Task ExportObjAsync() => ExportAsync("obj", mesh => Export(mesh, MeshFiles.WriteObj));

    /// <summary>Saves the shown object as PLY where the user chooses.</summary>
    [RelayCommand]
    private Task ExportPlyAsync() => ExportAsync("ply", mesh => Export(mesh, MeshFiles.WritePly));

    private static byte[] Export(Mesh3D mesh, Action<Mesh3D, Stream> write)
    {
        using var stream = new MemoryStream();
        write(mesh, stream);
        return stream.ToArray();
    }

    private async Task ExportAsync(string extension, Func<Mesh3D, byte[]> write)
    {
        if (Mesh is not { } mesh)
        {
            return;
        }

        string stem = ResultName.Length == 0 ? "object" : ResultName;
        byte[] bytes = await Task.Run(() => write(mesh));
        await Exporter.SaveAsync(Services.Platform, "Export 3D object", $"{stem}.{extension}", bytes);
    }

    /// <summary>Adds further views (several files at once) for a multi-view reconstruction model.</summary>
    [RelayCommand]
    private async Task AddViewsAsync()
    {
        var files = await Services.Platform.PickFilesAsync("Add views", [ImageFiles.Filter, new FileFilter("All files", ["*"])], allowMultiple: true);
        foreach (string file in files)
        {
            await AddViewAsync(file);
        }
    }

    /// <summary>Adds the image file <paramref name="path"/> as a further view.</summary>
    /// <param name="path">An image file.</param>
    /// <returns>Whether the file was usable (otherwise the notice says why).</returns>
    internal async Task<bool> AddViewAsync(string path)
    {
        ImageInputViewModel? view = null;
        int index = ExtraViews.Count + 1;
        string label = ReconstructsScene || index >= MaxImages ? string.Create(CultureInfo.InvariantCulture, $"View {index + 1}") : ((ObjectSide)index).ToString();
        view = new ImageInputViewModel(Services.Platform, text => Notice = text, label,
            ReconstructsScene ? "Drop another view of the scene here or choose a file." : "Drop another side of the object here or choose a file.", () =>
            {
                if (view is { HasImage: false })
                {
                    ExtraViews.Remove(view);
                }

                OnInputChanged();
            });
        if (!await view.SetFileAsync(path))
        {
            return false;
        }

        ExtraViews.Add(view);
        return true;
    }

    /// <summary>Removes every further view.</summary>
    [RelayCommand]
    private void ClearViews() => ExtraViews.Clear();

    /// <summary>Cancels the queued and running generations.</summary>
    [RelayCommand]
    private void Cancel() => Queue.CancelAll();

    private static ParameterPanelViewModel<MeshGenerationOptions> CreateParameters(StudioServices services)
    {
        ParameterViewModel[] parameters =
        [
            new ChoiceParameterViewModel("resolution", "Detail", "Cells per side of the grid the surface is extracted from. Finer grids give more triangles and take longer.",
                s_resolutionChoices, DefaultResolution.ToString(CultureInfo.InvariantCulture)),
            new BoolParameterViewModel("background", "Remove background",
                "Cut the object out of the image first: with the background model chosen on the page (BiRefNet, RMBG-2.0) when one is loaded, else by removing the plain " +
                "background around the object. Turn it off for an image that is already cut out on gray.", true),
            new NumberParameterViewModel("foreground", "Object size", "How much of the image the object fills after cropping (percent).", 50, 100, 5, 85),
            new NumberParameterViewModel("steps", "Steps", "Denoising steps of diffusion models (Hunyuan3D, TRELLIS). More are slower and often finer; " +
                "the default is the model's own (few for distilled turbo models).", MinSteps, MaxSteps, 1, DefaultSteps),
            new NumberParameterViewModel("guidance", "Guidance", "How closely diffusion models follow the image or the prompt.", MinGuidance, MaxGuidance, 0.5, DefaultGuidance),
            new TextParameterViewModel("seed", "Seed", "Fixes the noise of diffusion models; empty is random.", "Random"),
            new NumberParameterViewModel("confidence", "Drop least confident", "Multi-view models: the share of the least confident pixels left out of the point cloud (percent).",
                0, 95, 5, 50),
            new ChoiceParameterViewModel("points", "Points from", "Multi-view models: the depth maps unprojected with the predicted cameras (more accurate) or the point map the model predicts directly.",
                [new("depth", "Depth + cameras"), new("pointmap", "Point map")], "depth"),
            new ChoiceParameterViewModel("fit", "Fit views", "Multi-view models: crop each view to the model's width (and at most a square), or pad it to a square with white so no pixel is lost.",
                [new("crop", "Crop"), new("pad", "Pad")], "crop"),
        ];
        var presets = Presets(DefaultSteps, DefaultGuidance, DefaultResolution, s_resolutionChoices);
        return new ParameterPanelViewModel<MeshGenerationOptions>(services.Pages, "3d", parameters, panel =>
        {
            _ = SeedParser.TryRead(panel.GetText("seed"), out long? seed);
            return new MeshGenerationOptions
            {
                Resolution = int.Parse(panel.GetChoice("resolution"), CultureInfo.InvariantCulture),
                RemoveBackground = panel.GetBool("background"),
                ForegroundRatio = (float)(panel.GetNumber("foreground") / 100),
                Diffusion = new MeshDiffusionOptions
                {
                    Steps = panel.GetInt("steps"),
                    GuidanceScale = (float)panel.GetNumber("guidance"),
                    Seed = seed,
                },
                Reconstruction = new SceneReconstructionOptions
                {
                    ConfidencePercentile = (float)panel.GetNumber("confidence"),
                    PointSource = panel.GetChoice("points") == "pointmap" ? ReconstructionPointSource.PointMap : ReconstructionPointSource.DepthAndCameras,
                    ViewFit = panel.GetChoice("fit") == "pad" ? ViewFit.Pad : ViewFit.Crop,
                },
            };
        }, presets);
    }

    /// <summary>A view of a tracking run as the page shows it afterwards.</summary>
    private sealed record TrackViewSource(string Title, byte[]? Preview, int Width, int Height);
}
