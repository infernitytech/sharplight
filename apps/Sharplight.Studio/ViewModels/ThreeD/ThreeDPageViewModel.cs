using System.Diagnostics;
using System.Globalization;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Models;
using Sharplight.Studio.Controls;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services;
using Sharplight.Studio.Services.Imaging;
using Sharplight.Studio.Services.Pages;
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
/// </summary>
internal sealed partial class ThreeDPageViewModel : InferencePageViewModel
{
    /// <summary>The stored mesh a run is restored from.</summary>
    internal const string PlyName = "mesh.ply";

    /// <summary>The stored mesh in binary glTF.</summary>
    internal const string GlbName = "mesh.glb";

    /// <summary>The gallery thumbnail.</summary>
    internal const string PreviewName = "preview.png";

    private const int PreviewSize = 320;
    private static readonly string[] s_diffusionKeys = ["steps", "guidance", "seed"];

    private MeshGeneratorCapabilities? _capabilities;

    /// <param name="services">The services.</param>
    /// <param name="navigator">Moves to the library and Discover.</param>
    public ThreeDPageViewModel(StudioServices services, INavigator navigator)
        : base(services, navigator, ModelKinds.ThreeDGeneration, "3d", CreateParameters(services))
    {
        Source = new ImageInputViewModel(services.Platform, text => Notice = text, "Image",
            "Drop a picture of one object here or choose a file (PNG, JPEG, WebP, BMP, GIF). A plain background works best.", OnInputChanged);
        foreach (string key in s_diffusionKeys)
        {
            Panel.SetVisible(key, false);   // shown once a probed model says it denoises
        }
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

    /// <summary>The prompt, for models that take one.</summary>
    [ObservableProperty]
    public partial string Prompt { get; set; } = "";

    /// <summary>The chosen model takes a prompt (known once it has been probed).</summary>
    [ObservableProperty]
    public partial bool AcceptsPrompt { get; set; }

    /// <summary>The chosen model needs an image (true until a probe says otherwise).</summary>
    [ObservableProperty]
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
        : "";

    /// <summary>The task that reads the chosen model's capabilities (completed when there is none to read).</summary>
    internal Task ModelProbe { get; private set; } = Task.CompletedTask;

    /// <summary>The model takes an image and no prompt, so the image is required.</summary>
    private bool NeedsImage => AcceptsImage && !AcceptsPrompt;

    /// <summary>The model takes only a prompt.</summary>
    private bool NeedsPrompt => AcceptsPrompt && !AcceptsImage;

    /// <inheritdoc/>
    protected override void OnModelChanged(ILoadedModel? model)
    {
        _capabilities = null;
        ModelInfo = "";
        AcceptsImage = true;
        AcceptsPrompt = false;
        foreach (string key in s_diffusionKeys)
        {
            Panel.SetVisible(key, false);   // until the probe says the model denoises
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

            Show(mesh, record.Input.TryGetValue("image", out var image) ? Path.GetFileNameWithoutExtension(image) : "object");
        }
        catch (Exception error) when (error is IOException or InvalidDataException)
        {
            Notice = $"The stored object cannot be read: {error.Message}";
        }
    }

    partial void OnPromptChanged(string value) => OnInputChanged();

    private void OnInputChanged()
    {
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
            Services.Dispatcher.Post(() =>
            {
                if (!ReferenceEquals(model, SelectedModel))
                {
                    return;
                }

                _capabilities = capabilities;
                AcceptsImage = capabilities.AcceptsImage;
                AcceptsPrompt = capabilities.AcceptsPrompt;
                foreach (string key in s_diffusionKeys)
                {
                    Panel.SetVisible(key, capabilities.Denoises);
                }

                string input = (capabilities.AcceptsImage, capabilities.AcceptsPrompt) switch
                {
                    (true, true) => "image and prompt",
                    (false, true) => "prompt",
                    _ => "image",
                };
                ModelInfo = $"{input} to {(capabilities.Output == MeshOutputKind.PointCloud ? "point cloud" : "mesh")}";
                OnInputChanged();
            });
        }
        catch (Exception error) when (error is not OutOfMemoryException)
        {
            Services.Dispatcher.Post(() => ModelInfo = "");
        }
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

        Panel.Persist();
        Notice = "";
        var request = new MeshGenerationRequest { Image = image, Prompt = prompt.Length > 0 ? prompt : null };
        Queue.Enqueue(title, model.Id, context => GenerateAsync(model, request, options, values, input, name, title, context));
        OnPropertyChanged(nameof(IsGenerating));
        RunCommand.NotifyCanExecuteChanged();
    }

    private async Task GenerateAsync(ILoadedModel model, MeshGenerationRequest request, MeshGenerationOptions options, Dictionary<string, string> values,
        Dictionary<string, string> input, string name, string title, RunContext context)
    {
        var watch = Stopwatch.StartNew();
        Mesh3D? mesh = null;
        RunOutcome outcome = RunOutcome.Completed;
        string? error = null;
        try
        {
            context.Report(null, "Loading the model");
            using var lease = await model.AcquireClientAsync<IMeshGenerator>(context.CancellationToken).ConfigureAwait(false);
            context.Report(0, "Generating");
            var progress = new Progress<double>(share => context.Report(share, "Generating"));
            mesh = (await lease.Client.GenerateAsync(request, options, progress, context.CancellationToken).ConfigureAwait(false)).WithNormals();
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
                [GlbName] = MeshFiles.ToGlb(mesh),
                [PlyName] = MeshFiles.ToPly(mesh),
            };
            var shown = mesh;
            Services.Dispatcher.Post(() => Show(shown, name));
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
            Files = files is null ? [] : [PreviewName, GlbName, PlyName],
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

    /// <summary>Shows <paramref name="mesh"/> in the viewer.</summary>
    /// <param name="mesh">The object.</param>
    /// <param name="name">The name exports start from.</param>
    internal void Show(Mesh3D mesh, string name)
    {
        Mesh = mesh;
        ResultName = name;
        ResultSummary = Describe(mesh);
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
        return shape + string.Create(culture, $" · {size.X:0.##} × {size.Y:0.##} × {size.Z:0.##}") + (mesh.Colors is null ? "" : " · vertex colours");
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
    private Task ExportGlbAsync() => ExportAsync("glb", MeshFiles.ToGlb);

    /// <summary>Saves the shown object as Wavefront OBJ where the user chooses.</summary>
    [RelayCommand]
    private Task ExportObjAsync() => ExportAsync("obj", mesh => new System.Text.UTF8Encoding(false).GetBytes(MeshFiles.ToObj(mesh)));

    /// <summary>Saves the shown object as PLY where the user chooses.</summary>
    [RelayCommand]
    private Task ExportPlyAsync() => ExportAsync("ply", MeshFiles.ToPly);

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

    /// <summary>Cancels the queued and running generations.</summary>
    [RelayCommand]
    private void Cancel() => Queue.CancelAll();

    private static ParameterPanelViewModel<MeshGenerationOptions> CreateParameters(StudioServices services)
    {
        ParameterViewModel[] parameters =
        [
            new ChoiceParameterViewModel("resolution", "Detail", "Cells per side of the grid the surface is extracted from. Finer grids give more triangles and take longer.",
                [new("128", "Low (128)"), new("256", "Medium (256)"), new("384", "High (384)"), new("512", "Very high (512)")], "256"),
            new BoolParameterViewModel("background", "Remove background", "Cut the object out of the image first. Turn it off for an image that already has a plain background.", true),
            new NumberParameterViewModel("foreground", "Object size", "How much of the image the object fills after cropping (percent).", 50, 100, 5, 85),
            new NumberParameterViewModel("steps", "Steps", "Denoising steps of diffusion models (Hunyuan3D, TRELLIS). More are slower and often finer.", 5, 100, 1, 30),
            new NumberParameterViewModel("guidance", "Guidance", "How closely diffusion models follow the image or the prompt.", 1, 15, 0.5, 5),
            new TextParameterViewModel("seed", "Seed", "Fixes the noise of diffusion models; empty is random.", "Random"),
        ];
        ParameterPreset[] presets =
        [
            new("Draft", new() { ["resolution"] = "128", ["steps"] = "15" }, BuiltIn: true),
            new("Default", new() { ["resolution"] = "256", ["steps"] = "30" }, BuiltIn: true),
            new("Fine", new() { ["resolution"] = "384", ["steps"] = "50" }, BuiltIn: true),
        ];
        return new ParameterPanelViewModel<MeshGenerationOptions>(services.Pages, "3d", parameters, panel =>
        {
            _ = SeedParser.TryRead(panel.GetText("seed"), out long? seed);
            return new MeshGenerationOptions
            {
                Resolution = int.Parse(panel.GetChoice("resolution"), CultureInfo.InvariantCulture),
                RemoveBackground = panel.GetBool("background"),
                ForegroundRatio = (float)(panel.GetNumber("foreground") / 100),
                Steps = panel.GetInt("steps"),
                GuidanceScale = (float)panel.GetNumber("guidance"),
                Seed = seed,
            };
        }, presets);
    }
}
