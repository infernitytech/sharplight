using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Models;
using Sharplight.Robotics;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services;
using Sharplight.Studio.Services.Imaging;
using Sharplight.Studio.Services.Pages;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.ViewModels.Inference;
using Sharplight.Studio.ViewModels.Inference.Parameters;
using Sharplight.Vision;

namespace Sharplight.Studio.ViewModels.Robotics;

/// <summary>
/// The Robotics page (kind <c>robot-action</c>): vision-language-action policies (<see cref="IRobotActionPredictor"/>, OpenVLA). The user gives the
/// model's camera image(s) and an instruction and chooses the dataset whose action statistics turn the prediction into the robot's units; the page
/// shows the predicted action(s) as a table of steps × dimensions with the normalized values and the raw action tokens, keeps every run in the
/// history and exports it as JSON or CSV. Built from the shared inference blocks (picker, parameters, queue, history, outputs).
/// </summary>
internal sealed partial class RoboticsPageViewModel : InferencePageViewModel
{
    /// <summary>The dataset chosen when the model has it (OpenVLA's default: BridgeData V2 on a WidowX arm).</summary>
    public const string DefaultDataset = "bridge_orig";

    private const string ActionName = "action.json";
    private const string CsvName = "action.csv";
    private const string DatasetKey = "dataset";

    private RobotActionFile? _result;

    /// <param name="services">The services.</param>
    /// <param name="navigator">Moves to the library and Discover.</param>
    public RoboticsPageViewModel(StudioServices services, INavigator navigator)
        : base(services, navigator, ModelKinds.RobotAction, "robotics", CreateParameters(services))
    {
        // The dataset is chosen on the input card, beside the instruction it belongs to; the panel still stores it with the presets and the history.
        Panel.SetVisible(DatasetKey, false);
        SetImageCount(1);
    }

    /// <inheritdoc/>
    public override string Title => "Robotics";

    /// <inheritdoc/>
    public override string Icon => "IconChip";

    /// <inheritdoc/>
    public override string KindNoun => "robotics";

    /// <summary>The typed parameter panel (maps to <see cref="RobotActionOptions"/>).</summary>
    public ParameterPanelViewModel<RobotActionOptions> Panel => (ParameterPanelViewModel<RobotActionOptions>)Parameters;

    /// <summary>The dataset choice (the model's <see cref="IRobotActionPredictor.Datasets"/> once it has been probed).</summary>
    public ChoiceParameterViewModel Dataset => (ChoiceParameterViewModel)Panel.Parameters.Single(parameter => parameter.Key == DatasetKey);

    /// <summary>The camera images, as many as the model takes (<see cref="IRobotActionPredictor.ImageCount"/>; one until a model is probed).</summary>
    public ObservableCollection<ImageInputViewModel> Cameras { get; } = [];

    /// <summary>What the robot should do, for example <c>pick up the red block</c>.</summary>
    [ObservableProperty]
    public partial string Instruction { get; set; } = "";

    /// <summary>The model's datasets, horizon and action dimension, once known.</summary>
    [ObservableProperty]
    public partial string ModelInfo { get; set; } = "";

    /// <summary>A prediction is queued or running.</summary>
    public bool IsPredicting => Queue.IsBusy;

    /// <summary>Why <see cref="RunCommand"/> cannot run, for the hint under the button; empty when it can.</summary>
    public string RunHint
        => !HasModel ? "Load a robotics model first."
            : Cameras.Any(camera => !camera.HasImage) ? (Cameras.Count == 1 ? "Choose the camera image first." : $"Choose all {Cameras.Count} camera images first.")
            : string.IsNullOrWhiteSpace(Instruction) ? "Type an instruction first."
            : "";

    /// <summary>The names of the action dimensions (the table's column headings).</summary>
    public ObservableCollection<string> Labels { get; } = [];

    /// <summary>The table: per step the action, the normalized values and the tokens.</summary>
    public ObservableCollection<RobotActionRowViewModel> Rows { get; } = [];

    /// <summary>Instruction, dataset and shape of the shown result.</summary>
    [ObservableProperty]
    public partial string ResultSummary { get; set; } = "";

    /// <summary>The shown result, or null.</summary>
    public RobotActionFile? Result => _result;

    /// <summary>There is a result to show.</summary>
    public bool HasResult => _result is not null;

    /// <summary>The task that reads the chosen model's datasets and image count (completed when there is none to read).</summary>
    internal Task ModelProbe { get; private set; } = Task.CompletedTask;

    /// <inheritdoc/>
    protected override void OnModelChanged(ILoadedModel? model)
    {
        ModelInfo = "";
        ModelProbe = model is { State: ResidentState.Ready } ? ProbeAsync(model) : Task.CompletedTask;
        OnInputChanged();
    }

    /// <inheritdoc/>
    protected override void OnModelStateChanged(ILoadedModel model)
    {
        if (model.State == ResidentState.Ready && ModelInfo.Length == 0 && ModelProbe.IsCompleted)
        {
            ModelProbe = ProbeAsync(model);
        }
    }

    /// <inheritdoc/>
    protected override void OnBusyChanged()
    {
        OnPropertyChanged(nameof(IsPredicting));
        RunCommand.NotifyCanExecuteChanged();
    }

    /// <inheritdoc/>
    protected override void Restore(RunRecord record)
    {
        string path = Archive.PathOf(record, ActionName);
        if (!File.Exists(path))
        {
            Notice = "The stored action is gone.";
            return;
        }

        RobotActionFile file;
        try
        {
            file = PageJson.Read(path, StudioJsonContext.Default.RobotActionFile);
        }
        catch (Exception error) when (error is IOException or JsonException)
        {
            Notice = $"The stored action cannot be read: {error.Message}";
            return;
        }

        if (!Dataset.Choices.Any(choice => choice.Value == file.Dataset))
        {
            Dataset.SetChoices([.. Dataset.Choices, new ParameterChoice(file.Dataset, file.Dataset)]);
        }

        Panel.Apply(record.Options);
        Instruction = file.Instruction;
        for (int i = 0; i < Cameras.Count; i++)
        {
            string image = Archive.PathOf(record, CameraFileName(i, Cameras.Count));
            if (File.Exists(image))
            {
                _ = Cameras[i].SetFileAsync(image);
            }
        }

        Show(file);
    }

    partial void OnInstructionChanged(string value) => OnInputChanged();

    private void OnInputChanged()
    {
        OnPropertyChanged(nameof(RunHint));
        RunCommand.NotifyCanExecuteChanged();
    }

    /// <summary>Gives the page <paramref name="count"/> camera inputs, keeping the images already chosen.</summary>
    private void SetImageCount(int count)
    {
        count = Math.Max(1, count);
        if (count == Cameras.Count)
        {
            return;
        }

        var kept = Cameras.Select(camera => camera.HasImage ? (camera.Image, camera.Path) : default).ToList();
        Cameras.Clear();
        for (int i = 0; i < count; i++)
        {
            var camera = new ImageInputViewModel(Services.Platform, text => Notice = text, count == 1 ? "Camera image" : $"Camera image {i + 1}",
                count == 1 ? "Drop the robot's camera view here, or choose a file (OpenVLA: the third-person view of the workspace)." : $"Drop camera view {i + 1} here, or choose a file.",
                OnInputChanged);
            if (i < kept.Count && kept[i].Image is { } image)
            {
                camera.Set(image, kept[i].Path);
            }

            Cameras.Add(camera);
        }

        OnInputChanged();
    }

    private bool CanRun() => RunHint.Length == 0;

    /// <summary>Reads the datasets, image count, horizon and action dimension of the model and fills the dataset choice (bridge_orig when present).</summary>
    private async Task ProbeAsync(ILoadedModel model)
    {
        try
        {
            using var lease = await model.AcquireClientAsync<IRobotActionPredictor>(CancellationToken.None).ConfigureAwait(false);
            var predictor = lease.Client;
            var datasets = predictor.Datasets.ToList();
            int images = predictor.ImageCount;
            int horizon = predictor.Horizon;
            var dimensions = datasets.Select(dataset => predictor.GetActionDimension(dataset)).Distinct().ToList();
            Services.Dispatcher.Post(() =>
            {
                if (!ReferenceEquals(model, SelectedModel))
                {
                    return;
                }

                if (datasets.Count > 0)
                {
                    Dataset.SetChoices([.. datasets.Select(dataset => new ParameterChoice(dataset, dataset))], datasets.Contains(DefaultDataset) ? DefaultDataset : datasets[0]);
                }

                SetImageCount(images);
                ModelInfo = ModelText(datasets.Count, images, horizon, dimensions);
                OnInputChanged();
            });
        }
        catch (Exception error) when (error is not OutOfMemoryException)
        {
            Services.Dispatcher.Post(() => ModelInfo = "");
        }
    }

    private static string ModelText(int datasets, int images, int horizon, IReadOnlyList<int> dimensions)
    {
        string dimension = dimensions.Count == 1 ? $"{dimensions[0]}-dimensional actions" : $"{string.Join(" / ", dimensions)}-dimensional actions";
        return string.Create(CultureInfo.InvariantCulture,
            $"{datasets} {(datasets == 1 ? "dataset" : "datasets")} · {images} {(images == 1 ? "camera" : "cameras")} · {(horizon == 1 ? "1 step" : $"{horizon} steps")} of {dimension}");
    }

    /// <summary>Predicts the action for the camera image(s) and the instruction with the chosen model and dataset.</summary>
    [RelayCommand(CanExecute = nameof(CanRun))]
    private void Run()
    {
        var model = SelectedModel!;
        var images = Cameras.Select(camera => camera.Image!).ToList();
        var names = Cameras.Select(camera => camera.Name).ToList();
        string instruction = Instruction.Trim();
        var options = Panel.Options;
        var values = Panel.Snapshot();
        string title = instruction.Length > 60 ? instruction[..57] + "..." : instruction;
        Panel.Persist();
        Notice = "";
        Queue.Enqueue(title, model.Id, context => PredictAsync(model, images, names, instruction, options, values, title, context));
        OnPropertyChanged(nameof(IsPredicting));
        RunCommand.NotifyCanExecuteChanged();
    }

    private async Task PredictAsync(ILoadedModel model, IReadOnlyList<RgbImage> images, IReadOnlyList<string> names, string instruction, RobotActionOptions options,
        Dictionary<string, string> values, string title, RunContext context)
    {
        var watch = Stopwatch.StartNew();
        RobotActionFile? file = null;
        RunOutcome outcome = RunOutcome.Completed;
        string? error = null;
        try
        {
            context.Report(null, "Loading the model");
            using var lease = await model.AcquireClientAsync<IRobotActionPredictor>(context.CancellationToken).ConfigureAwait(false);
            context.Report(null, "Predicting");
            var result = await lease.Client.PredictAsync(new RobotObservation { Images = images, Instruction = instruction }, options, context.CancellationToken).ConfigureAwait(false);
            file = BuildFile(result, instruction, names);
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
        var metadata = new Dictionary<string, string> { ["time"] = $"{seconds:0.00} s" };
        if (file is not null)
        {
            metadata["dataset"] = file.Dataset;
            metadata["action"] = string.Create(CultureInfo.InvariantCulture, $"{file.Horizon} × {file.Dimension}");
            Services.Dispatcher.Post(() => Show(file));
        }

        var files = new Dictionary<string, byte[]>();
        for (int i = 0; i < images.Count; i++)
        {
            files[CameraFileName(i, images.Count)] = ImageFiles.ToPng(images[i]);
        }

        if (file is not null)
        {
            files[CsvName] = new System.Text.UTF8Encoding(false).GetBytes(file.ToCsv());
            files[ActionName] = JsonSerializer.SerializeToUtf8Bytes(file, StudioJsonContext.Default.RobotActionFile);
        }

        var record = new RunRecord
        {
            Id = PageArchive.NewId(),
            Title = title,
            Model = model.Id,
            Outcome = outcome,
            Seconds = seconds,
            Error = error,
            Input = new Dictionary<string, string> { ["instruction"] = instruction, ["image"] = string.Join(", ", names) },
            Options = values,
            Metadata = metadata,
            Preview = file is null ? null : Preview(file),
            Files = file is null ? [] : [.. files.Keys.Order(StringComparer.Ordinal)],
        };
        if (outcome != RunOutcome.Cancelled)
        {
            Archived(record, file is null ? null : files);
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

    /// <summary>The stored form of a prediction.</summary>
    /// <param name="result">The prediction.</param>
    /// <param name="instruction">The instruction it was made for.</param>
    /// <param name="images">The names of the camera images.</param>
    internal static RobotActionFile BuildFile(RobotActionResult result, string instruction, IReadOnlyList<string> images) => new()
    {
        Instruction = instruction,
        Dataset = result.Dataset,
        Images = [.. images],
        Horizon = result.Horizon,
        Dimension = result.Dimension,
        Labels = RobotActionFile.LabelsFor(result.Dimension),
        Actions = [.. result.Actions],
        Normalized = [.. result.NormalizedActions],
        Tokens = [.. result.Tokens],
    };

    /// <summary>The name a run stores camera image <paramref name="index"/> under.</summary>
    private static string CameraFileName(int index, int count) => count == 1 ? "camera.png" : string.Create(CultureInfo.InvariantCulture, $"camera-{index + 1}.png");

    private static string Preview(RobotActionFile file)
    {
        var first = file.Labels.Zip(file.Actions.Take(file.Dimension), (label, value) => $"{label} {Format(value)}");
        return string.Join(", ", first);
    }

    private static string Format(float value) => value.ToString("0.0000", CultureInfo.InvariantCulture);

    private void Show(RobotActionFile file)
    {
        _result = file;
        Labels.Clear();
        foreach (string label in file.Labels)
        {
            Labels.Add(label);
        }

        Rows.Clear();
        bool tokens = file.Tokens.Length == file.Horizon * file.Dimension && file.Tokens.Length > 0;
        for (int step = 0; step < file.Horizon; step++)
        {
            string prefix = file.Horizon == 1 ? "" : string.Create(CultureInfo.InvariantCulture, $"Step {step + 1} · ");
            int start = step * file.Dimension;
            Rows.Add(new RobotActionRowViewModel(prefix.Length == 0 ? "Action" : prefix + "action", [.. file.Actions.Skip(start).Take(file.Dimension).Select(Format)], IsAction: true));
            Rows.Add(new RobotActionRowViewModel(prefix + "normalized", [.. file.Normalized.Skip(start).Take(file.Dimension).Select(Format)], IsAction: false));
            if (tokens)
            {
                Rows.Add(new RobotActionRowViewModel(prefix + "tokens", [.. file.Tokens.Skip(start).Take(file.Dimension).Select(token => token.ToString(CultureInfo.InvariantCulture))], IsAction: false));
            }
        }

        ResultSummary = string.Create(CultureInfo.InvariantCulture,
            $"“{file.Instruction}” · dataset {file.Dataset} · {(file.Horizon == 1 ? "1 step" : $"{file.Horizon} steps")} × {file.Dimension} dimensions");
        OnPropertyChanged(nameof(Result));
        OnPropertyChanged(nameof(HasResult));
    }

    /// <summary>Saves the action as CSV where the user chooses.</summary>
    [RelayCommand]
    private async Task ExportCsvAsync()
    {
        if (_result is { } file)
        {
            await Exporter.SaveTextAsync(Services.Platform, "Export action", "robot-action.csv", file.ToCsv());
        }
    }

    /// <summary>Saves the action as JSON where the user chooses.</summary>
    [RelayCommand]
    private async Task ExportJsonAsync()
    {
        if (_result is { } file)
        {
            await Exporter.SaveAsync(Services.Platform, "Export action", "robot-action.json",
                JsonSerializer.SerializeToUtf8Bytes(file, StudioJsonContext.Default.RobotActionFile));
        }
    }

    /// <summary>Cancels the queued and running predictions.</summary>
    [RelayCommand]
    private void Cancel() => Queue.CancelAll();

    private static ParameterPanelViewModel<RobotActionOptions> CreateParameters(StudioServices services)
    {
        ParameterViewModel[] parameters =
        [
            new ChoiceParameterViewModel(DatasetKey, "Dataset",
                "The robot and setup whose action statistics turn the prediction into the robot's units (OpenVLA: bridge_orig is a WidowX arm, fractal20220817_data Google's robot).",
                [new ParameterChoice("", "Model default")]),
        ];
        return new ParameterPanelViewModel<RobotActionOptions>(services.Pages, "robotics", parameters, panel =>
        {
            string dataset = panel.GetChoice(DatasetKey);
            return new RobotActionOptions { Dataset = dataset.Length == 0 ? null : dataset };
        });
    }
}
