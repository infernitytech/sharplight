using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text.Json;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Classification;
using Sharplight.Models;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services;
using Sharplight.Studio.Services.Imaging;
using Sharplight.Studio.Services.Pages;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.ViewModels.Inference;
using Sharplight.Studio.ViewModels.Inference.Parameters;
using Sharplight.Studio.ViewModels.Vision;

namespace Sharplight.Studio.ViewModels.Classify;

/// <summary>
/// The Classify page: one page for the encoder classifiers, with the mode chosen by the loaded model's kind. Text classification shows the
/// labels of the model's head (sentiment, topic, ...) as ranked score bars; an NLI model (zero-shot) scores the candidate labels the user types,
/// optionally several at once (multi-label) through a hypothesis template, and classifies with the labels of its own head when there are no
/// candidates; token classification shows the text with its entities highlighted, a list of them (label, text, confidence, character range) and an
/// aggregation choice; entity extraction (GLiNER) finds the entities of the types the user names (threshold, nested, several types per span) and shows
/// them the same way; a GLiNER bi-encoder (<see cref="IEntityExtractor.PrecomputesEntityTypes"/>) gets a hint that its entity types are encoded once
/// and reused. Results export as JSON. Built from the shared inference blocks.
/// </summary>
internal sealed partial class ClassifyPageViewModel : InferencePageViewModel
{
    private const string ResultName = "result.json";
    private const int TitleLength = 48;

    private static readonly string[] s_kinds = [ModelKinds.TextClassification, ModelKinds.ZeroShotClassification, ModelKinds.TokenClassification, ModelKinds.EntityExtraction];

    /// <summary>The entity types the box starts with.</summary>
    internal const string DefaultEntityTypes = "person, organization, location, date";

    /// <summary>The hint shown in entity mode when the model is a GLiNER bi-encoder.</summary>
    internal const string BiEncoderHint = "Bi-encoder: the entity types are encoded once, apart from the text, and reused while they stay the same, so further runs only read the text.";

    private ClassificationResultFile? _file;

    // What the entity extractor of a model reported for PrecomputesEntityTypes (learned from a lease of the loaded model, never by loading it).
    private readonly ConditionalWeakTable<ILoadedModel, StrongBox<bool>> _precomputes = [];
    private ILoadedModel? _probing;

    /// <param name="services">The services.</param>
    /// <param name="navigator">Moves to the library and Discover.</param>
    public ClassifyPageViewModel(StudioServices services, INavigator navigator)
        : base(services, navigator, s_kinds, "classify", CreateParameters(services))
    {
        ApplyMode();
    }

    /// <inheritdoc/>
    public override string Title => "Classify";

    /// <inheritdoc/>
    public override string Icon => "IconTag";

    /// <inheritdoc/>
    public override string KindNoun => "text classification";

    /// <summary>The typed parameter panel (maps to <see cref="ClassifyOptions"/>).</summary>
    public ParameterPanelViewModel<ClassifyOptions> Panel => (ParameterPanelViewModel<ClassifyOptions>)Parameters;

    /// <summary>What the chosen model does (from its kind).</summary>
    public ClassifyMode Mode { get; private set; }

    /// <summary>The text to classify.</summary>
    [ObservableProperty]
    public partial string InputText { get; set; } = "";

    /// <summary>The candidate labels of a zero-shot run, separated by commas or lines.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(RunText))]
    public partial string Candidates { get; set; } = "";

    /// <summary>The entity types of an entity extraction (any words: "person", "medication", "date of birth"), separated by commas or lines.</summary>
    [ObservableProperty]
    public partial string EntityTypes { get; set; } = DefaultEntityTypes;

    /// <summary>The entity types box is shown (an entity extraction model).</summary>
    public bool ShowEntityTypes => Mode == ClassifyMode.Entities;

    /// <summary>
    /// The chosen entity extraction model is a GLiNER bi-encoder (<see cref="IEntityExtractor.PrecomputesEntityTypes"/>): it encodes the entity types
    /// apart from the text and its client keeps their embeddings, so <see cref="BiEncoderHint"/> is shown. Known once the model is loaded.
    /// </summary>
    public bool ShowBiEncoderHint => Mode == ClassifyMode.Entities && SelectedModel is { } model && _precomputes.TryGetValue(model, out var known) && known.Value;

    /// <summary>The bi-encoder hint (<see cref="BiEncoderHint"/>).</summary>
    public string BiEncoderHintText => BiEncoderHint;

    /// <summary>The last probe of the chosen model's entity extractor (for tests); completed when none ran.</summary>
    internal Task EntityTypesProbe { get; private set; } = Task.CompletedTask;

    /// <summary>The page is classifying (a run is queued or running).</summary>
    public bool IsRunning => Queue.IsBusy;

    /// <summary>The candidate labels box is shown (an NLI model).</summary>
    public bool ShowCandidates => Mode == ClassifyMode.ZeroShot;

    /// <summary>The text of the run button.</summary>
    public string RunText => Mode switch
    {
        ClassifyMode.ZeroShot when ParseCandidates(Candidates).Count > 0 => "Score labels",
        ClassifyMode.Token or ClassifyMode.Entities => "Find entities",
        _ => "Classify",
    };

    /// <summary>What the model does, in words, under the input.</summary>
    public string ModeDescription => Mode switch
    {
        ClassifyMode.Text => "Text classification: the labels of the model (sentiment, topic, ...) with their scores.",
        ClassifyMode.ZeroShot => "Zero-shot classification: type candidate labels and the model scores how well each fits the text; without labels it classifies with its own labels.",
        ClassifyMode.Token => "Token classification: the entities (people, places, organizations, ...) the text contains, highlighted in it.",
        ClassifyMode.Entities => "Entity extraction: type the entity types to look for (any words, e.g. person, medication, date of birth) and the model finds them in the text.",
        _ => "Load a text classification model to classify text.",
    };

    /// <summary>The result's mode (<c>labels</c> or <c>entities</c>), or empty.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasResult), nameof(ShowRows), nameof(ShowEntities))]
    public partial string ResultMode { get; set; } = "";

    /// <summary>There is a result to show.</summary>
    public bool HasResult => ResultMode.Length > 0;

    /// <summary>The labels with score bars are shown.</summary>
    public bool ShowRows => ResultMode == "labels";

    /// <summary>The highlighted text and the entity list are shown.</summary>
    public bool ShowEntities => ResultMode == "entities";

    /// <summary>The labels of a text or zero-shot result, best first.</summary>
    public ObservableCollection<VisionRowViewModel> Rows { get; } = [];

    /// <summary>The entities of a token result, in text order.</summary>
    public ObservableCollection<EntityRowViewModel> Entities { get; } = [];

    /// <summary>The classified text cut into plain pieces and entities (token result).</summary>
    [ObservableProperty]
    public partial IReadOnlyList<EntitySegment> Segments { get; set; } = [];

    /// <summary>The line under the result: model, tokens and counts.</summary>
    [ObservableProperty]
    public partial string ResultSummary { get; set; } = "";

    /// <summary>Why <see cref="RunCommand"/> cannot run, for the hint under the button; empty when it can.</summary>
    public string RunHint => !HasModel ? "Load a text classification model first."
        : string.IsNullOrWhiteSpace(InputText) ? "Type some text first."
        : Mode == ClassifyMode.Entities && ParseCandidates(EntityTypes).Count == 0 ? "Type the entity types to look for." : "";

    /// <summary>The labels of a candidate list: separated by commas or lines, trimmed, without duplicates.</summary>
    /// <param name="text">The text the user typed.</param>
    internal static IReadOnlyList<string> ParseCandidates(string text) => VisionPageViewModel.ParseCandidates(text);

    /// <inheritdoc/>
    protected override void OnModelChanged(ILoadedModel? model)
    {
        var before = Mode;
        ApplyMode();
        if (Mode != before)
        {
            ClearResult();
        }

        ProbeEntityTypes(model);
    }

    /// <inheritdoc/>
    protected override void OnModelStateChanged(ILoadedModel model) => ProbeEntityTypes(model);

    /// <summary>
    /// Asks a loaded entity extraction model whether it precomputes entity types (<see cref="ShowBiEncoderHint"/>). Only a resident model is asked, so
    /// choosing a sleeping model does not load it; its first run (or its load finishing) tells instead.
    /// </summary>
    private void ProbeEntityTypes(ILoadedModel? model)
    {
        OnPropertyChanged(nameof(ShowBiEncoderHint));
        if (Mode != ClassifyMode.Entities || model is null || model.State is not (ResidentState.Ready or ResidentState.Busy)
            || _precomputes.TryGetValue(model, out _) || ReferenceEquals(_probing, model))
        {
            return;
        }

        _probing = model;
        EntityTypesProbe = ProbeAsync(model);
    }

    private async Task ProbeAsync(ILoadedModel model)
    {
        try
        {
            using var lease = await model.AcquireClientAsync<IEntityExtractor>(CancellationToken.None).ConfigureAwait(false);
            bool precomputes = lease.Client.PrecomputesEntityTypes;
            Services.Dispatcher.Post(() => Learned(model, precomputes));
        }
        catch (Exception failure) when (failure is not OutOfMemoryException)
        {
            // The hint is optional: a model that fails here fails visibly on its run.
        }
        finally
        {
            Services.Dispatcher.Post(() =>
            {
                if (ReferenceEquals(_probing, model))
                {
                    _probing = null;
                }
            });
        }
    }

    private void Learned(ILoadedModel model, bool precomputes)
    {
        _precomputes.AddOrUpdate(model, new StrongBox<bool>(precomputes));
        OnPropertyChanged(nameof(ShowBiEncoderHint));
    }

    /// <inheritdoc/>
    protected override void OnBusyChanged()
    {
        OnPropertyChanged(nameof(IsRunning));
        RunCommand.NotifyCanExecuteChanged();
    }

    partial void OnInputTextChanged(string value)
    {
        OnPropertyChanged(nameof(RunHint));
        RunCommand.NotifyCanExecuteChanged();
    }

    partial void OnEntityTypesChanged(string value)
    {
        OnPropertyChanged(nameof(RunHint));
        RunCommand.NotifyCanExecuteChanged();
    }

    private void ApplyMode()
    {
        Mode = SelectedModel?.Kind switch
        {
            ModelKinds.TextClassification => ClassifyMode.Text,
            ModelKinds.ZeroShotClassification => ClassifyMode.ZeroShot,
            ModelKinds.TokenClassification => ClassifyMode.Token,
            ModelKinds.EntityExtraction => ClassifyMode.Entities,
            _ => ClassifyMode.None,
        };
        bool labels = Mode is ClassifyMode.Text or ClassifyMode.ZeroShot or ClassifyMode.None;
        Panel.SetVisible("topk", labels);
        Panel.SetVisible("scoring", labels);
        Panel.SetVisible("template", Mode == ClassifyMode.ZeroShot);
        Panel.SetVisible("multilabel", Mode == ClassifyMode.ZeroShot);
        Panel.SetVisible("aggregation", Mode == ClassifyMode.Token);
        Panel.SetVisible("threshold", Mode == ClassifyMode.Entities);
        Panel.SetVisible("nested", Mode == ClassifyMode.Entities);
        Panel.SetVisible("multitype", Mode == ClassifyMode.Entities);
        OnPropertyChanged(nameof(Mode));
        OnPropertyChanged(nameof(RunText));
        OnPropertyChanged(nameof(ModeDescription));
        OnPropertyChanged(nameof(ShowCandidates));
        OnPropertyChanged(nameof(ShowEntityTypes));
        OnPropertyChanged(nameof(ShowBiEncoderHint));
        OnPropertyChanged(nameof(RunHint));
        RunCommand.NotifyCanExecuteChanged();
    }

    private void ClearResult()
    {
        _file = null;
        Rows.Clear();
        Entities.Clear();
        Segments = [];
        ResultSummary = "";
        ResultMode = "";
    }

    private bool CanRun() => HasModel && Mode != ClassifyMode.None && !string.IsNullOrWhiteSpace(InputText)
        && (Mode != ClassifyMode.Entities || ParseCandidates(EntityTypes).Count > 0);

    /// <summary>Classifies the text with the chosen model and the current parameters.</summary>
    [RelayCommand(CanExecute = nameof(CanRun))]
    private void Run()
    {
        var model = SelectedModel!;
        string text = InputText;
        var mode = Mode;
        var candidates = mode switch
        {
            ClassifyMode.ZeroShot => ParseCandidates(Candidates),
            ClassifyMode.Entities => ParseCandidates(EntityTypes),
            _ => [],
        };
        var options = Panel.Options;
        var values = Panel.Snapshot();
        string title = text.Length <= TitleLength ? text : text[..TitleLength].TrimEnd() + "…";
        title = title.ReplaceLineEndings(" ");
        Panel.Persist();
        Notice = "";
        Queue.Enqueue(title, model.Id, context => ClassifyAsync(model, text, mode, candidates, options, values, title, context));
        OnPropertyChanged(nameof(IsRunning));
        RunCommand.NotifyCanExecuteChanged();
    }

    private async Task ClassifyAsync(ILoadedModel model, string text, ClassifyMode mode, IReadOnlyList<string> candidates, ClassifyOptions options,
        Dictionary<string, string> values, string title, RunContext context)
    {
        var watch = Stopwatch.StartNew();
        var token = context.CancellationToken;
        ClassificationResultFile? file = null;
        RunOutcome outcome = RunOutcome.Completed;
        string? error = null;
        try
        {
            context.Report(null, "Loading the model");
            switch (mode)
            {
                case ClassifyMode.Token:
                {
                    using var lease = await model.AcquireClientAsync<ITokenClassifier>(token).ConfigureAwait(false);
                    context.Report(null, "Finding entities");
                    var result = (await lease.Client.ClassifyAsync([text], options.Token, token).ConfigureAwait(false))[0];
                    file = new ClassificationResultFile
                    {
                        Mode = "token",
                        Text = text,
                        Model = model.Id,
                        Tokens = result.TokenCount,
                        Entities = [.. result.Entities.Select(entity => new ClassificationEntityRecord(entity.Label, entity.Score, entity.Text, entity.Start, entity.End))],
                    };
                    break;
                }

                case ClassifyMode.Entities:
                {
                    using var lease = await model.AcquireClientAsync<IEntityExtractor>(token).ConfigureAwait(false);
                    bool precomputes = lease.Client.PrecomputesEntityTypes;
                    Services.Dispatcher.Post(() => Learned(model, precomputes));
                    context.Report(null, "Finding entities");
                    var result = (await lease.Client.ExtractAsync([text], candidates, options.Entities, token).ConfigureAwait(false))[0];
                    file = new ClassificationResultFile
                    {
                        Mode = "entities",
                        Text = text,
                        Model = model.Id,
                        Tokens = result.TokenCount,
                        Candidates = [.. candidates],
                        Entities = [.. result.Entities.Select(entity => new ClassificationEntityRecord(entity.Label, entity.Score, entity.Text, entity.Start, entity.End))],
                    };
                    break;
                }

                case ClassifyMode.ZeroShot when candidates.Count > 0:
                {
                    using var lease = await model.AcquireClientAsync<IZeroShotTextClassifier>(token).ConfigureAwait(false);
                    context.Report(null, "Scoring the labels");
                    var result = (await lease.Client.ClassifyAsync([text], candidates, options.ZeroShot, token).ConfigureAwait(false))[0];
                    file = Labels("zero-shot", text, model.Id, result, options.TopK, candidates);
                    break;
                }

                case ClassifyMode.Text or ClassifyMode.ZeroShot:
                {
                    using var lease = await model.AcquireClientAsync<ITextClassifier>(token).ConfigureAwait(false);
                    context.Report(null, "Classifying");
                    var result = (await lease.Client.ClassifyAsync([text], options.Text, token).ConfigureAwait(false))[0];
                    file = Labels("text", text, model.Id, result, options.TopK, []);
                    break;
                }

                default:
                    throw new NotSupportedException("The chosen model is not a text classification model.");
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
        string preview = "";
        if (file is not null)
        {
            metadata["tokens"] = file.Tokens.ToString(CultureInfo.InvariantCulture);
            preview = IsEntityResult(file)
                ? $"{file.Entities.Count} entities"
                : file.Labels.Count > 0 ? $"{file.Labels[0].Label} {VisionRowViewModel.Percent(file.Labels[0].Score)}" : "";
            var shown = file;
            Services.Dispatcher.Post(() =>
            {
                Notice = "";
                Show(shown, seconds);
            });
        }

        if (outcome != RunOutcome.Cancelled)
        {
            var input = new Dictionary<string, string> { ["text"] = text };
            if (candidates.Count > 0)
            {
                input[mode == ClassifyMode.Entities ? "entity types" : "labels"] = string.Join(", ", candidates);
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
                Preview = preview,
                Files = file is null ? [] : [ResultName],
            };
            Archived(record, file is null ? null : new Dictionary<string, byte[]>
            {
                [ResultName] = JsonSerializer.SerializeToUtf8Bytes(file, StudioJsonContext.Default.ClassificationResultFile),
            });
        }

        if (outcome == RunOutcome.Cancelled)
        {
            throw new OperationCanceledException(token);
        }

        if (error is not null)
        {
            Services.Dispatcher.Post(() => Notice = error);
            throw new InvalidOperationException(error);
        }
    }

    private static ClassificationResultFile Labels(string mode, string text, string model, TextClassificationResult result, int topK, IReadOnlyList<string> candidates)
    {
        var labels = result.Predictions.OrderByDescending(prediction => prediction.Score).Select(prediction => new ClassificationLabelRecord(prediction.Label, prediction.Score));
        return new ClassificationResultFile
        {
            Mode = mode,
            Text = text,
            Model = model,
            Tokens = result.TokenCount,
            Candidates = [.. candidates],
            Labels = [.. topK > 0 ? labels.Take(topK) : labels],
        };
    }

    /// <inheritdoc/>
    protected override void Restore(RunRecord record)
    {
        string path = Archive.PathOf(record, ResultName);
        if (!File.Exists(path))
        {
            Notice = "The stored result is gone.";
            return;
        }

        var file = PageJson.Read(path, StudioJsonContext.Default.ClassificationResultFile);
        Panel.Apply(record.Options);
        InputText = file.Text;
        if (file.Mode == "entities")
        {
            EntityTypes = string.Join(", ", file.Candidates);
        }
        else
        {
            Candidates = string.Join(", ", file.Candidates);
        }

        Notice = "";
        Show(file, record.Seconds);
    }

    private void Show(ClassificationResultFile file, double seconds)
    {
        _file = file;
        Rows.Clear();
        Entities.Clear();
        Segments = [];
        if (IsEntityResult(file))
        {
            bool tagged = file.Mode == "token";
            var colors = new Dictionary<string, string>(StringComparer.Ordinal);
            string ColorOf(string label)
            {
                // A token classifier's B- / I- pieces of one type share a color; extracted entity types are whatever the user typed.
                string group = tagged ? EntityGroup(label) : label;
                if (!colors.TryGetValue(group, out string? color))
                {
                    color = $"#{ImageAnnotator.ColorOf(colors.Count):X6}";
                    colors[group] = color;
                }

                return color;
            }

            foreach (var entity in file.Entities)
            {
                Entities.Add(new EntityRowViewModel(entity, ColorOf(entity.Label)));
            }

            Segments = BuildSegments(file.Text, file.Entities, ColorOf);
            ResultSummary = $"{file.Entities.Count} {(file.Entities.Count == 1 ? "entity" : "entities")} · {file.Tokens} tokens · {seconds:0.0} s · {file.Model}";
            ResultMode = "entities";
        }
        else
        {
            foreach (var label in file.Labels)
            {
                Rows.Add(new VisionRowViewModel(label.Label, label.Score));
            }

            ResultSummary = $"{file.Labels.Count} {(file.Labels.Count == 1 ? "label" : "labels")} · {file.Tokens} tokens · {seconds:0.0} s · {file.Model}";
            ResultMode = "labels";
        }
    }

    private static bool IsEntityResult(ClassificationResultFile file) => file.Mode is "token" or "entities";

    /// <summary>The group an entity label belongs to: the label without its <c>B-</c> or <c>I-</c> prefix, so the pieces of one entity type share a color.</summary>
    /// <param name="label">The entity label.</param>
    internal static string EntityGroup(string label)
        => label.Length > 2 && label[1] == '-' && label[0] is 'B' or 'I' ? label[2..] : label;

    /// <summary>
    /// Cuts <paramref name="text"/> into plain pieces and the entities, in text order; an entity that overlaps the one before it, or lies outside the text, is left out.
    /// </summary>
    /// <param name="text">The classified text.</param>
    /// <param name="entities">The entities, with the character range of each.</param>
    /// <param name="colorOf">The highlight color of a label.</param>
    internal static IReadOnlyList<EntitySegment> BuildSegments(string text, IReadOnlyList<ClassificationEntityRecord> entities, Func<string, string> colorOf)
    {
        var segments = new List<EntitySegment>();
        int position = 0;
        foreach (var entity in entities.OrderBy(entity => entity.Start).ThenBy(entity => entity.End))
        {
            if (entity.Start < position || entity.End <= entity.Start || entity.End > text.Length)
            {
                continue;
            }

            if (entity.Start > position)
            {
                segments.Add(new EntitySegment(text[position..entity.Start], null, null));
            }

            segments.Add(new EntitySegment(text[entity.Start..entity.End], entity.Label, colorOf(entity.Label)));
            position = entity.End;
        }

        if (position < text.Length)
        {
            segments.Add(new EntitySegment(text[position..], null, null));
        }

        return segments;
    }

    /// <summary>Saves the result as JSON where the user chooses.</summary>
    [RelayCommand]
    private async Task ExportJsonAsync()
    {
        if (_file is { } file)
        {
            await Exporter.SaveAsync(Services.Platform, "Export result", "classification.json", JsonSerializer.SerializeToUtf8Bytes(file, StudioJsonContext.Default.ClassificationResultFile));
        }
    }

    /// <summary>Copies the result (the labels with scores, or the entities) to the clipboard.</summary>
    [RelayCommand]
    private Task CopyAsync()
        => Services.Platform.CopyTextAsync(ShowEntities
            ? string.Join('\n', Entities.Select(entity => $"{entity.Label}\t{entity.Text}\t{entity.ScoreText}\t{entity.Range}"))
            : string.Join('\n', Rows.Select(row => $"{row.Label}\t{row.ScoreText}")));

    /// <summary>Cancels the queued and running runs.</summary>
    [RelayCommand]
    private void Cancel() => Queue.CancelAll();

    private static ParameterPanelViewModel<ClassifyOptions> CreateParameters(StudioServices services)
    {
        ParameterViewModel[] parameters =
        [
            new NumberParameterViewModel("topk", "Labels shown", "How many labels the result lists; 0 lists all.", 0, 50, 1, 5),
            new ChoiceParameterViewModel("scoring", "Scoring", "How the model's logits become scores: Auto follows the model (softmax over exclusive labels, sigmoid for multi-label models), None shows raw logits.",
                [.. Enum.GetValues<ClassifierScoring>().Select(scoring => new ParameterChoice(scoring.ToString(), scoring.ToString()))], nameof(ClassifierScoring.Auto)),
            new TextParameterViewModel("template", "Hypothesis template", "The sentence each candidate label is put into; {} stands for the label.", ZeroShotClassificationOptions.DefaultHypothesisTemplate, ZeroShotClassificationOptions.DefaultHypothesisTemplate),
            new BoolParameterViewModel("multilabel", "Multi-label", "Score every label on its own (several can be true) instead of sharing one probability among them.", false),
            new NumberParameterViewModel("threshold", "Threshold", "Entities whose score is not above this are dropped; lower finds more (and more doubtful) entities.", 0.05, 0.95, 0.05, 0.5),
            new BoolParameterViewModel("nested", "Nested entities", "Allow an entity inside another one (\"New York\" in \"University of New York\"); off keeps entities apart.", false),
            new BoolParameterViewModel("multitype", "Several types per span", "Let the same words be an entity of several types at once.", false),
            new ChoiceParameterViewModel("aggregation", "Aggregation", "How tokens become entities: None lists every token, Simple joins neighbours of one entity, First, Average and Max pick the score of its sub-words.",
                [.. Enum.GetValues<TokenAggregation>().Select(aggregation => new ParameterChoice(aggregation.ToString(), aggregation.ToString()))], nameof(TokenAggregation.Simple)),
        ];
        return new ParameterPanelViewModel<ClassifyOptions>(services.Pages, "classify", parameters, panel =>
        {
            var scoring = Enum.Parse<ClassifierScoring>(panel.GetChoice("scoring"));
            string template = panel.GetText("template");
            return new ClassifyOptions(
                new TextClassificationOptions { TopK = panel.GetInt("topk"), Scoring = scoring },
                new ZeroShotClassificationOptions { HypothesisTemplate = template.Length > 0 ? template : ZeroShotClassificationOptions.DefaultHypothesisTemplate, MultiLabel = panel.GetBool("multilabel") },
                new TokenClassificationOptions { Aggregation = Enum.Parse<TokenAggregation>(panel.GetChoice("aggregation")) },
                panel.GetInt("topk"),
                new EntityExtractionOptions { Threshold = (float)panel.GetNumber("threshold"), Flat = !panel.GetBool("nested"), MultiLabel = panel.GetBool("multitype") });
        });
    }
}
