using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Bio;
using Sharplight.Models;
using Sharplight.Studio.Controls;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services;
using Sharplight.Studio.Services.Pages;
using Sharplight.Studio.Services.Platform;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.ViewModels.Inference;
using Sharplight.Studio.ViewModels.Inference.Parameters;

namespace Sharplight.Studio.ViewModels.Bio;

/// <summary>
/// The Bio page (kind <c>bio-sequence</c>, ESM-2): a protein or nucleotide sequence (pasted or a FASTA file's first record) goes to the model's
/// <see cref="IBioSequenceModel"/> in one of four modes — embed (the mean vector, copied or exported, and the per-residue matrix as CSV or
/// <c>.npy</c>), predict (the most likely residue at every position, masked ones filled in, and a positions × letters probability heat map),
/// variant scan (a list of variants, or every single substitution as a positions × letters score heat map; CSV export) and contacts (models with a
/// contact head: the residue × residue contact probabilities as a square heat map with the most likely long-range pairs; CSV / <c>.npy</c> export).
/// Causal DNA models (<see cref="IBioSequenceModel.IsCausal"/>: Evo, which Studio lists as bio-sequence models) have no masked predictions or contacts:
/// their modes are embed, variant scan (log-likelihood ratios) and likelihood (the sequence's log-likelihood, sum and mean per token, #1865). Built from
/// the shared inference blocks (picker, parameters, queue, history, outputs).
/// </summary>
internal sealed partial class BioPageViewModel : InferencePageViewModel
{
    /// <summary>
    /// Residue tokens a full masked-marginal scan sends per <see cref="IBioSequenceModel.ScoreVariantsAsync"/> call (each scanned position is one masked copy of
    /// the sequence): a step of the progress bar, and a bound on the logits a call holds.
    /// </summary>
    internal const int ScanTokensPerCall = 8192;

    private const string ResultName = "bio.json";
    private const string ResiduesName = "residues.npy";
    private const string ContactsName = "contacts.npy";

    /// <summary>Contact pairs listed under the map (the most likely ones at least <see cref="ContactSeparation"/> apart).</summary>
    internal const int TopContactCount = 10;

    /// <summary>The smallest sequence separation of a listed contact pair (the usual contact-precision convention).</summary>
    internal const int ContactSeparation = 6;
    private const string MaskedMarginal = "masked";
    private const string WildTypeMarginal = "wild-type";
    private const string LogLikelihoodRatio = "log-likelihood-ratio";
    private static readonly FileFilter s_sequenceFiles = new("Sequences", ["*.fasta", "*.fa", "*.faa", "*.fna", "*.txt"]);
    private static readonly FileFilter s_allFiles = new("All files", ["*"]);

    private BioResultFile? _result;
    private float[]? _residueRows;
    private string _maskToken = "<mask>";
    private int _maxLength;
    private bool? _predictsContacts;

    /// <param name="services">The services.</param>
    /// <param name="navigator">Moves to the library and Discover.</param>
    public BioPageViewModel(StudioServices services, INavigator navigator)
        : base(services, navigator, ModelKinds.BioSequence, "bio", CreateParameters(services))
    {
        UpdateMode();
    }

    /// <inheritdoc/>
    public override string Title => "Protein / DNA";

    /// <inheritdoc/>
    public override string Icon => "IconBio";

    /// <inheritdoc/>
    public override string KindNoun => "protein / DNA";

    /// <summary>The typed parameter panel (maps to <see cref="BioVariantScoringOptions"/>).</summary>
    public ParameterPanelViewModel<BioVariantScoringOptions> Panel => (ParameterPanelViewModel<BioVariantScoringOptions>)Parameters;

    /// <summary>The sequence as typed or pasted (residue letters or FASTA; whitespace is ignored).</summary>
    [ObservableProperty]
    public partial string SequenceText { get; set; } = "";

    /// <summary>The caret of the sequence box (where <see cref="InsertMaskCommand"/> writes the mask token).</summary>
    [ObservableProperty]
    public partial int SequenceCaret { get; set; }

    /// <summary>Name (FASTA header) and length of the sequence, or empty.</summary>
    [ObservableProperty]
    public partial string SequenceSummary { get; set; } = "";

    /// <summary>The mode: 0 embed, 1 predict, 2 variant scan, 3 contacts, 4 likelihood.</summary>
    [ObservableProperty]
    public partial int ModeIndex { get; set; }

    /// <summary>The mode.</summary>
    public BioMode Mode => (BioMode)Math.Clamp(ModeIndex, 0, (int)BioMode.Likelihood);

    /// <summary>
    /// The chosen model is a causal language model (Evo; known once the model was probed): the page offers embed, variant scan (log-likelihood
    /// ratios) and likelihood instead of masked predictions and contacts.
    /// </summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsMasked))]
    public partial bool IsCausal { get; set; }

    /// <summary>The chosen model is not causal (the masked-LM modes are offered).</summary>
    public bool IsMasked => !IsCausal;

    /// <summary>The mode is embed.</summary>
    public bool IsEmbedMode => Mode == BioMode.Embed;

    /// <summary>The mode is predict.</summary>
    public bool IsPredictMode => Mode == BioMode.Predict;

    /// <summary>The mode is variant scan.</summary>
    public bool IsScanMode => Mode == BioMode.Scan;

    /// <summary>The mode is contacts.</summary>
    public bool IsContactsMode => Mode == BioMode.Contacts;

    /// <summary>The mode is likelihood.</summary>
    public bool IsLikelihoodMode => Mode == BioMode.Likelihood;

    /// <summary>The scan scores every single substitution instead of the listed variants.</summary>
    [ObservableProperty]
    public partial bool ScanAll { get; set; }

    /// <summary>The variants to score (<c>K2R</c>, <c>A4G:Y5F</c>; separated by spaces, commas or lines).</summary>
    [ObservableProperty]
    public partial string VariantsText { get; set; } = "";

    /// <summary>The label of the run button.</summary>
    public string RunText => Mode switch
    {
        BioMode.Embed => "Embed",
        BioMode.Predict => "Predict",
        BioMode.Contacts => "Predict contacts",
        BioMode.Likelihood => "Score sequence",
        _ => "Score",
    };

    /// <summary>The model's alphabet, embedding size and length limit, once known.</summary>
    [ObservableProperty]
    public partial string ModelInfo { get; set; } = "";

    /// <summary>The page is running (a run is queued or running).</summary>
    public bool IsRunning => Queue.IsBusy;

    /// <summary>Why <see cref="RunCommand"/> cannot run, for the hint under the button; empty when it can.</summary>
    public string RunHint => RunProblem() ?? "";

    /// <summary>The name of the shown result (FASTA header, mode, length).</summary>
    [ObservableProperty]
    public partial string ResultSummary { get; set; } = "";

    /// <summary>There is a result to show.</summary>
    public bool HasResult => _result is not null;

    /// <summary>The shown result is an embedding.</summary>
    public bool HasEmbedding => _result?.Mode == BioMode.Embed;

    /// <summary>The shown result is a prediction.</summary>
    public bool HasPrediction => _result?.Mode == BioMode.Predict;

    /// <summary>The shown result is a variant scan.</summary>
    public bool HasScan => _result?.Mode == BioMode.Scan;

    /// <summary>The shown result is a contact map.</summary>
    public bool HasContacts => _result?.Mode == BioMode.Contacts;

    /// <summary>The shown result is a sequence likelihood.</summary>
    public bool HasLikelihood => _result?.Mode == BioMode.Likelihood;

    /// <summary>The shown likelihood: the sum and the mean per scored token (<c>log-likelihood −10.97 · mean −1.371 per token (8 scored)</c>).</summary>
    [ObservableProperty]
    public partial string LikelihoodText { get; set; } = "";

    /// <summary>The most likely contact pairs of the shown map, one per line (<c>K12 – L45  0.873</c>).</summary>
    [ObservableProperty]
    public partial string TopContactsText { get; set; } = "";

    /// <summary>The shown result has a per-residue embedding matrix to export.</summary>
    public bool HasResidueRows => _residueRows is not null;

    /// <summary>The first values of the mean embedding.</summary>
    [ObservableProperty]
    public partial string EmbeddingPreview { get; set; } = "";

    /// <summary>The prediction's most likely sequence.</summary>
    [ObservableProperty]
    public partial string MostLikelySequence { get; set; } = "";

    /// <summary>The masked positions of the prediction with their candidates.</summary>
    public ObservableCollection<BioMaskRowViewModel> MaskRows { get; } = [];

    /// <summary>The prediction has masked positions.</summary>
    public bool HasMaskRows => MaskRows.Count > 0;

    /// <summary>The scored variants of a list scan.</summary>
    public ObservableCollection<BioVariantRowViewModel> VariantRows { get; } = [];

    /// <summary>The scan was a variant list (rows to show).</summary>
    public bool HasVariantRows => VariantRows.Count > 0;

    /// <summary>The heat map of the prediction (probabilities) or of a full scan (scores).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasHeatMap))]
    public partial HeatMapData? HeatMap { get; set; }

    /// <summary>There is a heat map.</summary>
    public bool HasHeatMap => HeatMap is not null;

    /// <summary>What the heat map shows.</summary>
    [ObservableProperty]
    public partial string HeatMapCaption { get; set; } = "";

    /// <summary>The task that reads the chosen model's alphabet and limits (completed when there is none to read).</summary>
    internal Task ModelProbe { get; private set; } = Task.CompletedTask;

    /// <summary>The shown result.</summary>
    internal BioResultFile? Result => _result;

    /// <summary>Reads <paramref name="path"/> (FASTA or plain letters) into the sequence box.</summary>
    /// <param name="path">The file.</param>
    /// <returns>Whether the file held a sequence.</returns>
    public async Task<bool> SetFileAsync(string path)
    {
        Notice = "";
        try
        {
            string text = await File.ReadAllTextAsync(path);
            var (name, sequence) = BioSequenceInput.Parse(text);
            if (sequence.Length == 0)
            {
                Notice = $"{Path.GetFileName(path)} holds no sequence.";
                return false;
            }

            SequenceText = name.Length > 0 ? $">{name}\n{sequence}" : sequence;
            return true;
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            Notice = $"{Path.GetFileName(path)} cannot be read: {error.Message}";
            return false;
        }
    }

    /// <inheritdoc/>
    protected override void OnModelChanged(ILoadedModel? model)
    {
        ModelInfo = "";
        _maxLength = 0;
        _predictsContacts = null;
        IsCausal = false;
        ModelProbe = model is { State: ResidentState.Ready } ? ProbeAsync(model) : Task.CompletedTask;
        OnInputChanged();
    }

    /// <inheritdoc/>
    protected override void OnModelStateChanged(ILoadedModel model)
    {
        if (model.State == ResidentState.Ready && ModelInfo.Length == 0)
        {
            ModelProbe = ProbeAsync(model);
        }
    }

    /// <inheritdoc/>
    protected override void OnBusyChanged()
    {
        OnPropertyChanged(nameof(IsRunning));
        RunCommand.NotifyCanExecuteChanged();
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

        var file = PageJson.Read(path, StudioJsonContext.Default.BioResultFile);
        Panel.Apply(record.Options);
        float[]? rows = null;
        string residues = Archive.PathOf(record, ResiduesName);
        if (file.Mode == BioMode.Embed && File.Exists(residues))
        {
            try
            {
                rows = NpyMatrix.Read(File.ReadAllBytes(residues)).Values;
            }
            catch (InvalidDataException)
            {
                rows = null;
            }
        }

        string contacts = Archive.PathOf(record, ContactsName);
        if (file.Mode == BioMode.Contacts)
        {
            try
            {
                file.Contacts = File.Exists(contacts) ? NpyMatrix.Read(File.ReadAllBytes(contacts)).Values : null;
            }
            catch (InvalidDataException)
            {
                file.Contacts = null;
            }

            if (file.Contacts?.Length != file.Residues.Count * file.Residues.Count)
            {
                Notice = "The stored contact map is gone.";
                return;
            }
        }

        ModeIndex = (int)file.Mode;
        SequenceText = file.Name.Length > 0 ? $">{file.Name}\n{file.Sequence}" : file.Sequence;
        if (file.Mode == BioMode.Scan && file.Grid is null)
        {
            VariantsText = string.Join("\n", (file.Variants ?? []).Select(variant => variant.Variant));
        }

        ScanAll = file.Grid is not null;
        Show(file, rows);
    }

    partial void OnSequenceTextChanged(string value)
    {
        var (name, sequence) = BioSequenceInput.Parse(value);
        int count = BioSequenceInput.Residues(sequence).Count;
        int masks = BioSequenceInput.Residues(sequence).Count(residue => residue == _maskToken);
        SequenceSummary = count == 0 ? ""
            : (name.Length > 0 ? name + " · " : "") + Plural(count, "residue") + (masks > 0 ? $" · {masks} masked" : "");
        OnInputChanged();
    }

    partial void OnModeIndexChanged(int value) => UpdateMode();

    partial void OnIsCausalChanged(bool value)
    {
        // A causal model has no masked predictions or contacts, a masked model no likelihood: move to the counterpart mode.
        if (value && Mode is BioMode.Predict or BioMode.Contacts)
        {
            ModeIndex = (int)BioMode.Likelihood;
        }
        else if (!value && Mode == BioMode.Likelihood)
        {
            ModeIndex = (int)BioMode.Embed;
        }

        UpdateMode();
    }

    partial void OnScanAllChanged(bool value) => OnInputChanged();

    partial void OnVariantsTextChanged(string value) => OnInputChanged();

    private void UpdateMode()
    {
        // Causal models score variants by the log-likelihood ratio only (the engine's default for them): no choice to show.
        Panel.SetVisible("method", IsScanMode && !IsCausal);
        OnPropertyChanged(nameof(Mode));
        OnPropertyChanged(nameof(IsEmbedMode));
        OnPropertyChanged(nameof(IsPredictMode));
        OnPropertyChanged(nameof(IsScanMode));
        OnPropertyChanged(nameof(IsContactsMode));
        OnPropertyChanged(nameof(IsLikelihoodMode));
        OnPropertyChanged(nameof(RunText));
        OnInputChanged();
    }

    private void OnInputChanged()
    {
        OnPropertyChanged(nameof(RunHint));
        RunCommand.NotifyCanExecuteChanged();
    }

    private static string Format(double value) => value.ToString("0.####", CultureInfo.InvariantCulture);

    private static string Plural(int count, string noun) => count == 1 ? $"1 {noun}" : $"{count.ToString("N0", CultureInfo.InvariantCulture)} {noun}s";

    private string? RunProblem()
    {
        if (!HasModel)
        {
            return "Load a protein / DNA model first.";
        }

        var (_, sequence) = BioSequenceInput.Parse(SequenceText);
        var residues = BioSequenceInput.Residues(sequence);
        if (residues.Count == 0)
        {
            return "Paste a sequence or choose a FASTA file first.";
        }

        if (_maxLength > 0 && residues.Count + SpecialTokens > _maxLength)
        {
            return $"The sequence has {residues.Count} residues; the model takes at most {_maxLength - SpecialTokens}.";
        }

        if (IsCausal && Mode is BioMode.Predict or BioMode.Contacts)
        {
            return "This model is a causal DNA model: it has no masked predictions or contacts. Score the sequence's likelihood or its variants instead.";
        }

        if (!IsCausal && Mode == BioMode.Likelihood)
        {
            return "Sequence likelihoods need a causal model such as Evo; this one is a masked language model.";
        }

        if (Mode == BioMode.Contacts && _predictsContacts == false)
        {
            return "This model has no contact head (ESM-2 and ESM-1b checkpoints have one).";
        }

        if (Mode == BioMode.Scan && residues.Any(residue => residue.Length > 1))
        {
            return "Variant scans need the plain sequence, without mask tokens.";
        }

        return Mode == BioMode.Scan && !ScanAll && BioSequenceInput.Variants(VariantsText).Count == 0 ? "Enter variants (K2R, A4G:Y5F) or scan every substitution." : null;
    }

    private bool CanRun() => RunProblem() is null;

    /// <summary>The special tokens around a sequence: ESM's start and end tokens; none for causal models (Evo's byte tokens are the bases).</summary>
    private int SpecialTokens => IsCausal ? 0 : 2;

    /// <summary>Reads the alphabet, embedding size, mask token and length limit of the model.</summary>
    private async Task ProbeAsync(ILoadedModel model)
    {
        try
        {
            using var lease = await model.AcquireClientAsync<IBioSequenceModel>(CancellationToken.None).ConfigureAwait(false);
            string alphabet = lease.Client.Alphabet;
            int dimensions = lease.Client.EmbeddingLength;
            int max = lease.Client.MaxSequenceLength;
            string mask = lease.Client.MaskToken;
            bool contacts = lease.Client.PredictsContacts;
            bool causal = lease.Client.IsCausal;
            Services.Dispatcher.Post(() =>
            {
                if (!ReferenceEquals(model, SelectedModel))
                {
                    return;
                }

                _maxLength = max;
                _maskToken = mask;
                _predictsContacts = contacts;
                IsCausal = causal;
                ModelInfo = $"{alphabet} · {dimensions} dimensions · up to {Math.Max(0, max - SpecialTokens)} residues" + (contacts ? " · contacts" : "") + (causal ? " · causal" : "");
                OnInputChanged();
            });
        }
        catch (Exception error) when (error is not OutOfMemoryException)
        {
            Services.Dispatcher.Post(() => ModelInfo = "");
        }
    }

    /// <summary>Opens the file picker for a FASTA file.</summary>
    [RelayCommand]
    private async Task ChooseFileAsync()
    {
        var files = await Services.Platform.PickFilesAsync("Choose a FASTA file", [s_sequenceFiles, s_allFiles], allowMultiple: false);
        if (files.Count > 0)
        {
            await SetFileAsync(files[0]);
        }
    }

    /// <summary>Writes the mask token at the caret of the sequence box and moves to the predict mode.</summary>
    [RelayCommand]
    private void InsertMask()
    {
        if (IsCausal)
        {
            return;
        }

        int caret = Math.Clamp(SequenceCaret, 0, SequenceText.Length);
        SequenceText = SequenceText.Insert(caret, _maskToken);
        SequenceCaret = caret + _maskToken.Length;
        ModeIndex = (int)BioMode.Predict;
    }

    /// <summary>Runs the chosen mode on the sequence with the chosen model.</summary>
    [RelayCommand(CanExecute = nameof(CanRun))]
    private void Run()
    {
        var model = SelectedModel!;
        var (name, sequence) = BioSequenceInput.Parse(SequenceText);
        var mode = Mode;
        var variants = mode == BioMode.Scan && !ScanAll ? BioSequenceInput.Variants(VariantsText) : null;
        var options = Panel.Options;
        var values = Panel.Snapshot();
        string label = name.Length > 0 ? name : sequence.Length > 24 ? sequence[..24] + "…" : sequence;
        string title = $"{RunText} · {label}";
        Panel.Persist();
        Notice = "";
        Queue.Enqueue(title, model.Id, context => RunAsync(model, mode, name, sequence, variants, options, values, title, context));
        OnPropertyChanged(nameof(IsRunning));
        RunCommand.NotifyCanExecuteChanged();
    }

    private async Task RunAsync(ILoadedModel model, BioMode mode, string name, string sequence, IReadOnlyList<string>? variants, BioVariantScoringOptions options,
        Dictionary<string, string> values, string title, RunContext context)
    {
        var watch = Stopwatch.StartNew();
        BioResultFile? file = null;
        float[]? rows = null;
        RunOutcome outcome = RunOutcome.Completed;
        string? error = null;
        try
        {
            context.Report(null, "Loading the model");
            using var lease = await model.AcquireClientAsync<IBioSequenceModel>(context.CancellationToken).ConfigureAwait(false);
            var client = lease.Client;
            file = new BioResultFile
            {
                Mode = mode,
                Name = name,
                Sequence = sequence,
                Residues = BioSequenceInput.Residues(sequence),
                Alphabet = client.Alphabet,
                Letters = BioSequenceInput.Letters(client.Alphabet, client.Vocabulary.ToHashSet(StringComparer.Ordinal)),
            };
            switch (mode)
            {
                case BioMode.Embed:
                    context.Report(null, "Embedding");
                    rows = await EmbedAsync(client, file, context.CancellationToken).ConfigureAwait(false);
                    break;
                case BioMode.Predict:
                    context.Report(null, "Predicting");
                    await PredictAsync(client, file, context.CancellationToken).ConfigureAwait(false);
                    break;
                case BioMode.Contacts:
                    await ContactsAsync(client, file, context).ConfigureAwait(false);
                    break;
                case BioMode.Likelihood:
                    context.Report(null, "Scoring the sequence");
                    var likelihood = (await client.ScoreSequencesAsync([file.Sequence], context.CancellationToken).ConfigureAwait(false))[0];
                    file.LogLikelihood = likelihood.LogLikelihood;
                    file.ScoredTokens = likelihood.ScoredTokens;
                    break;
                default:
                    await ScanAsync(client, file, variants, options, context).ConfigureAwait(false);
                    break;
            }
        }
        catch (OperationCanceledException)
        {
            outcome = RunOutcome.Cancelled;
            file = null;
        }
        catch (Exception failure) when (failure is not OutOfMemoryException)
        {
            outcome = RunOutcome.Failed;
            // The model's input errors (a variant whose wild type differs, a sequence too long) are for the user: without the parameter name.
            error = failure.GetBaseException() is ArgumentException { ParamName: { } parameter } argument
                ? argument.Message.Replace($" (Parameter '{parameter}')", "", StringComparison.Ordinal)
                : failure.GetBaseException().Message;
            file = null;
        }

        double seconds = watch.Elapsed.TotalSeconds;
        var metadata = new Dictionary<string, string> { ["mode"] = mode.ToString().ToLowerInvariant(), ["time"] = $"{seconds:0.0} s" };
        Dictionary<string, byte[]>? files = null;
        if (file is not null)
        {
            metadata["residues"] = file.Residues.Count.ToString(CultureInfo.InvariantCulture);
            files = new Dictionary<string, byte[]> { [ResultName] = JsonSerializer.SerializeToUtf8Bytes(file, StudioJsonContext.Default.BioResultFile) };
            var utf8 = new System.Text.UTF8Encoding(false);
            switch (mode)
            {
                case BioMode.Embed:
                    files["embedding.csv"] = utf8.GetBytes(file.MeanCsv());
                    if (rows is not null && file.EmbeddingLength > 0)
                    {
                        files[ResiduesName] = NpyMatrix.Write(rows, rows.Length / file.EmbeddingLength, file.EmbeddingLength);
                    }

                    break;
                case BioMode.Predict:
                    files["prediction.csv"] = utf8.GetBytes(file.PredictionCsv());
                    break;
                case BioMode.Contacts:
                    files[ContactsName] = NpyMatrix.Write(file.Contacts!, file.Residues.Count, file.Residues.Count);
                    break;
                case BioMode.Likelihood:
                    files["likelihood.csv"] = utf8.GetBytes(file.LikelihoodCsv());
                    break;
                default:
                    metadata["method"] = file.Method ?? "";
                    files["scores.csv"] = utf8.GetBytes(file.ScoresCsv());
                    break;
            }

            var shown = file;
            var shownRows = rows;
            Services.Dispatcher.Post(() => Show(shown, shownRows));
        }

        var record = new RunRecord
        {
            Id = PageArchive.NewId(),
            Title = title,
            Model = model.Id,
            Outcome = outcome,
            Seconds = seconds,
            Error = error,
            Input = new Dictionary<string, string> { ["mode"] = mode.ToString().ToLowerInvariant(), ["sequence"] = sequence.Length > 60 ? sequence[..60] + "…" : sequence },
            Options = values,
            Metadata = metadata,
            Preview = file is null ? null : Summary(file),
            Files = files is null ? [] : [.. files.Keys],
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

    /// <summary>Embeds the sequence: the mean goes into <paramref name="file"/>, the per-residue matrix (row-major) is returned.</summary>
    private static async Task<float[]> EmbedAsync(IBioSequenceModel client, BioResultFile file, CancellationToken cancellationToken)
    {
        using var result = await client.EmbedAsync([file.Sequence], new BioSequenceEmbeddingOptions { IncludeResidues = true }, cancellationToken).ConfigureAwait(false);
        var embedding = result.Embeddings[0];
        file.EmbeddingLength = embedding.Dimensions;
        file.Mean = embedding.Vector.ToArray();
        return embedding.Residues.ToArray();
    }

    /// <summary>Predicts every position: the most likely sequence and the probabilities of the letters.</summary>
    private static async Task PredictAsync(IBioSequenceModel client, BioResultFile file, CancellationToken cancellationToken)
    {
        using var prediction = await client.PredictAsync(file.Sequence, cancellationToken).ConfigureAwait(false);
        var columns = file.Letters.Select(letter => IndexOf(prediction.Vocabulary, letter)).ToArray();
        file.MostLikely = prediction.MostLikelySequence();
        file.Probabilities = [];
        for (int p = 0; p < prediction.Length; p++)
        {
            var row = prediction.Position(p);
            var probabilities = new float[columns.Length];
            for (int l = 0; l < columns.Length; l++)
            {
                probabilities[l] = columns[l] < 0 ? 0 : MathF.Exp(row[columns[l]]);
            }

            file.Probabilities.Add(probabilities);
        }
    }

    /// <summary>
    /// Predicts the contact map. The engine's call is not interruptible once it runs (the first one compiles the contact graph, then the host
    /// computes layers · heads · L² · D multiply-adds), so a cancel returns at once and the abandoned map is disposed when it arrives.
    /// </summary>
    private static async Task ContactsAsync(IBioSequenceModel client, BioResultFile file, RunContext context)
    {
        context.Report(null, $"Predicting contacts of {Plural(file.Residues.Count, "residue")} (the first run compiles the contact graph)");
        var pending = client.PredictContactsAsync(file.Sequence, context.CancellationToken);
        try
        {
            await pending.WaitAsync(context.CancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (!pending.IsCompleted)
        {
            _ = pending.ContinueWith(task => task.Result.Dispose(), CancellationToken.None, TaskContinuationOptions.OnlyOnRanToCompletion, TaskScheduler.Default);
            throw;
        }

        using var map = await pending.ConfigureAwait(false);
        if (map.Length != file.Residues.Count)
        {
            throw new InvalidOperationException($"The model's contact map has {map.Length} rows for {Plural(file.Residues.Count, "residue")}.");
        }

        file.Contacts = map.Probabilities.ToArray();
        context.Report(1, "Predicted contacts");
    }

    private static int IndexOf(IReadOnlyList<string> vocabulary, string token)
    {
        for (int i = 0; i < vocabulary.Count; i++)
        {
            if (vocabulary[i] == token)
            {
                return i;
            }
        }

        return -1;
    }

    /// <summary>
    /// Scores the listed variants, or every single substitution: with masked marginals the positions go to the model in groups of about
    /// <see cref="ScanTokensPerCall"/> tokens (one masked copy per position), and the progress counts the positions done.
    /// </summary>
    private static async Task ScanAsync(IBioSequenceModel client, BioResultFile file, IReadOnlyList<string>? variants, BioVariantScoringOptions options, RunContext context)
    {
        if (client.IsCausal)
        {
            // Causal models (Evo) score the log-likelihood of the mutant sequence minus the wild type's, whatever the panel says.
            options = new BioVariantScoringOptions { Method = BioVariantScoring.LogLikelihoodRatio };
        }

        file.Method = options.Method switch
        {
            BioVariantScoring.WildTypeMarginal => WildTypeMarginal,
            BioVariantScoring.LogLikelihoodRatio => LogLikelihoodRatio,
            _ => MaskedMarginal,
        };
        if (variants is not null)
        {
            context.Report(null, "Scoring " + Plural(variants.Count, "variant"));
            var scores = await client.ScoreVariantsAsync(file.Sequence, variants, options, context.CancellationToken).ConfigureAwait(false);
            file.Variants = [.. scores.Select(score => new BioVariantRecord { Variant = score.Variant, Score = score.Score })];
            return;
        }

        var positions = Enumerable.Range(0, file.Residues.Count).Where(p => file.Letters.Contains(file.Residues[p])).ToList();
        var scanned = positions.ToHashSet();
        var grid = new List<float?[]?>(file.Residues.Count);
        for (int p = 0; p < file.Residues.Count; p++)
        {
            grid.Add(scanned.Contains(p) ? new float?[file.Letters.Count] : null);
        }

        // Masked marginals run one masked copy per position, log-likelihood ratios one whole sequence per substitution (letters − 1 per position).
        int perCall = options.Method switch
        {
            BioVariantScoring.WildTypeMarginal => Math.Max(1, positions.Count),
            BioVariantScoring.LogLikelihoodRatio => Math.Max(1, ScanChunk(file.Residues.Count) / Math.Max(1, file.Letters.Count - 1)),
            _ => ScanChunk(file.Residues.Count),
        };
        var all = new List<BioVariantRecord>();
        for (int start = 0; start < positions.Count; start += perCall)
        {
            context.CancellationToken.ThrowIfCancellationRequested();
            var chunk = positions.Skip(start).Take(perCall).ToList();
            context.Report(positions.Count == 0 ? null : (double)start / positions.Count,
                $"Position {chunk[0] + 1}–{chunk[^1] + 1} of {file.Residues.Count}");
            var cells = new List<(int Position, int Letter)>();
            var names = new List<string>();
            foreach (int p in chunk)
            {
                string wild = file.Residues[p];
                for (int l = 0; l < file.Letters.Count; l++)
                {
                    if (file.Letters[l] == wild)
                    {
                        grid[p]![l] = 0;
                        continue;
                    }

                    cells.Add((p, l));
                    names.Add($"{wild}{p + 1}{file.Letters[l]}");
                }
            }

            var scores = await client.ScoreVariantsAsync(file.Sequence, names, options, context.CancellationToken).ConfigureAwait(false);
            for (int i = 0; i < cells.Count; i++)
            {
                grid[cells[i].Position]![cells[i].Letter] = (float)scores[i].Score;
                all.Add(new BioVariantRecord { Variant = scores[i].Variant, Score = scores[i].Score });
            }
        }

        context.Report(1, "Scored");
        file.Grid = grid;
        file.Variants = all;
    }

    /// <summary>Positions per masked-marginal scan call for a sequence of <paramref name="residues"/>: about <see cref="ScanTokensPerCall"/> tokens, at least one.</summary>
    /// <param name="residues">The residue count.</param>
    internal static int ScanChunk(int residues) => Math.Max(1, ScanTokensPerCall / (residues + 2));

    private static string Summary(BioResultFile file) => file.Mode switch
    {
        BioMode.Embed => $"{file.EmbeddingLength}-float embedding of {Plural(file.Residues.Count, "residue")}",
        BioMode.Predict => $"{file.MostLikely}",
        BioMode.Contacts => $"contact map of {Plural(file.Residues.Count, "residue")}",
        BioMode.Likelihood => $"log-likelihood {Format(file.LogLikelihood ?? 0)} over {Plural(file.ScoredTokens, "scored token")}",
        _ => file.Grid is not null ? $"every substitution of {Plural(file.Residues.Count, "residue")}" : Plural(file.Variants?.Count ?? 0, "variant") + " scored",
    };

    private void Show(BioResultFile file, float[]? rows)
    {
        _result = file;
        _residueRows = rows;
        MaskRows.Clear();
        VariantRows.Clear();
        HeatMap = null;
        HeatMapCaption = "";
        TopContactsText = "";
        LikelihoodText = "";
        EmbeddingPreview = "";
        MostLikelySequence = "";
        string name = file.Name.Length > 0 ? file.Name + " · " : "";
        int count = file.Residues.Count;
        switch (file.Mode)
        {
            case BioMode.Embed:
                var mean = file.Mean ?? [];
                EmbeddingPreview = "[" + string.Join(", ", mean.Take(8).Select(value => value.ToString("0.0000", CultureInfo.InvariantCulture))) + (mean.Length > 8 ? ", …]" : "]");
                ResultSummary = $"{name}{Plural(count, "residue")} · embedding length {file.EmbeddingLength}"
                    + (rows is not null ? $" · per-residue matrix {(file.EmbeddingLength == 0 ? 0 : rows.Length / file.EmbeddingLength)} × {file.EmbeddingLength}" : "");
                break;
            case BioMode.Predict:
                ShowPrediction(file);
                ResultSummary = $"{name}{Plural(count, "residue")}" + (MaskRows.Count > 0 ? $" · {MaskRows.Count} masked" : "");
                break;
            case BioMode.Contacts:
                ShowContacts(file);
                ResultSummary = $"{name}{Plural(count, "residue")} · contact map {count} × {count}";
                break;
            case BioMode.Likelihood:
                LikelihoodText = $"log-likelihood {Format(file.LogLikelihood ?? 0)} · mean {Format(file.MeanLogLikelihood)} per token ({Plural(file.ScoredTokens, "scored token")})";
                ResultSummary = $"{name}{Plural(count, "residue")} · sequence log-likelihood (natural log; the first token is not scored)";
                break;
            default:
                ShowScan(file);
                ResultSummary = $"{name}{Plural(count, "residue")} · "
                    + file.Method switch { WildTypeMarginal => "wild-type marginals", LogLikelihoodRatio => "log-likelihood ratios", _ => "masked marginals" } + " · "
                    + (file.Grid is not null ? Plural(file.Variants?.Count ?? 0, "substitution") : Plural(VariantRows.Count, "variant"));
                break;
        }

        OnPropertyChanged(nameof(HasResult));
        OnPropertyChanged(nameof(HasEmbedding));
        OnPropertyChanged(nameof(HasPrediction));
        OnPropertyChanged(nameof(HasScan));
        OnPropertyChanged(nameof(HasContacts));
        OnPropertyChanged(nameof(HasLikelihood));
        OnPropertyChanged(nameof(HasResidueRows));
        OnPropertyChanged(nameof(HasMaskRows));
        OnPropertyChanged(nameof(HasVariantRows));
    }

    private void ShowPrediction(BioResultFile file)
    {
        MostLikelySequence = file.MostLikely ?? "";
        var probabilities = file.Probabilities ?? [];
        int columns = probabilities.Count;
        var values = new float[file.Letters.Count * columns];
        var marks = new int[columns];
        for (int p = 0; p < columns; p++)
        {
            marks[p] = p < file.Residues.Count ? file.Letters.IndexOf(file.Residues[p]) : -1;
            for (int l = 0; l < file.Letters.Count; l++)
            {
                values[(l * columns) + p] = probabilities[p][l];
            }
        }

        var labels = file.Residues.Take(columns).Select(residue => residue.Length == 1 ? residue : "·").ToList();
        HeatMap = new HeatMapData(file.Letters, labels, values, marks, 1, Diverging: false);
        HeatMapCaption = "Probability of each residue at each position (outlined: the input residue; · marks a masked position).";
        foreach (int p in file.MaskedPositions(_maskToken).Where(p => p < columns))
        {
            var top = file.Letters.Select((letter, index) => (Letter: letter, P: probabilities[p][index])).OrderByDescending(pair => pair.P).Take(3).ToList();
            MaskRows.Add(new BioMaskRowViewModel(p + 1, top[0].Letter,
                string.Join(" · ", top.Select(pair => $"{pair.Letter} {(pair.P * 100).ToString("0.0", CultureInfo.InvariantCulture)} %"))));
        }
    }

    private void ShowScan(BioResultFile file)
    {
        if (file.Grid is not { } grid)
        {
            foreach (var variant in file.Variants ?? [])
            {
                VariantRows.Add(new BioVariantRowViewModel(variant.Variant, variant.Score));
            }

            return;
        }

        int columns = grid.Count;
        var values = new float[file.Letters.Count * columns];
        Array.Fill(values, float.NaN);
        var marks = new int[columns];
        float limit = 0;
        for (int p = 0; p < columns; p++)
        {
            marks[p] = file.Letters.IndexOf(file.Residues[p]);
            if (grid[p] is not { } row)
            {
                continue;
            }

            for (int l = 0; l < file.Letters.Count; l++)
            {
                if (row[l] is { } score)
                {
                    values[(l * columns) + p] = score;
                    limit = Math.Max(limit, Math.Abs(score));
                }
            }
        }

        HeatMap = new HeatMapData(file.Letters, file.Residues, values, marks, limit, Diverging: true);
        HeatMapCaption = $"Score of every substitution (log p(mutant) − log p(wild type)): red, the model prefers the wild type; blue, the mutant. Outlined: the wild type. Range ±{limit.ToString("0.00", CultureInfo.InvariantCulture)}.";
    }

    private void ShowContacts(BioResultFile file)
    {
        var labels = file.Residues.Select(residue => residue.Length == 1 ? residue : "·").ToList();
        var marks = new int[labels.Count];
        Array.Fill(marks, -1);
        HeatMap = new HeatMapData(labels, labels, file.Contacts ?? [], marks, 1, Diverging: false, Square: true);
        HeatMapCaption = "Probability that two residues are in contact (Cβ atoms within 8 Å), residue × residue; the map is symmetric.";
        var top = file.TopContacts(TopContactCount, ContactSeparation);
        TopContactsText = string.Join("\n", top.Select(pair =>
            $"{labels[pair.I]}{pair.I + 1} – {labels[pair.J]}{pair.J + 1}".PadRight(16) + pair.Probability.ToString("0.000", CultureInfo.InvariantCulture)));
    }

    private string Stem()
    {
        var file = _result!;
        string name = new([.. file.Name.TakeWhile(c => !char.IsWhiteSpace(c) && c != '|').Where(c => char.IsLetterOrDigit(c) || c is '-' or '_' or '.')]);
        return name.Length > 0 ? name : "sequence";
    }

    /// <summary>Copies the mean embedding to the clipboard (comma-separated).</summary>
    [RelayCommand]
    private async Task CopyVectorAsync()
    {
        if (_result is { Mean: not null } file)
        {
            await Services.Platform.CopyTextAsync(file.MeanText());
        }
    }

    /// <summary>Saves the mean embedding as CSV.</summary>
    [RelayCommand]
    private async Task ExportVectorAsync()
    {
        if (_result is { Mean: not null } file)
        {
            await Exporter.SaveTextAsync(Services.Platform, "Export embedding", $"{Stem()}-embedding.csv", file.MeanCsv());
        }
    }

    /// <summary>Saves the per-residue embeddings as CSV.</summary>
    [RelayCommand]
    private async Task ExportResiduesCsvAsync()
    {
        if (_result is { } file && _residueRows is { } rows)
        {
            await Exporter.SaveTextAsync(Services.Platform, "Export per-residue embeddings", $"{Stem()}-residues.csv", file.ResiduesCsv(rows, file.EmbeddingLength));
        }
    }

    /// <summary>Saves the per-residue embeddings as a NumPy <c>.npy</c> matrix (residues × dimensions, float32).</summary>
    [RelayCommand]
    private async Task ExportResiduesNpyAsync()
    {
        if (_result is { EmbeddingLength: > 0 } file && _residueRows is { } rows)
        {
            await Exporter.SaveAsync(Services.Platform, "Export per-residue embeddings", $"{Stem()}-residues.npy",
                NpyMatrix.Write(rows, rows.Length / file.EmbeddingLength, file.EmbeddingLength));
        }
    }

    /// <summary>Saves the contact map as a NumPy <c>.npy</c> matrix (residues × residues, float32).</summary>
    [RelayCommand]
    private async Task ExportContactsNpyAsync()
    {
        if (_result is { Contacts: { } map } file)
        {
            await Exporter.SaveAsync(Services.Platform, "Export contact map", $"{Stem()}-contacts.npy", NpyMatrix.Write(map, file.Residues.Count, file.Residues.Count));
        }
    }

    /// <summary>Saves the prediction, the scores or the contacts as CSV.</summary>
    [RelayCommand]
    private async Task ExportCsvAsync()
    {
        if (_result is not { } file)
        {
            return;
        }

        if (file.Mode == BioMode.Predict)
        {
            await Exporter.SaveTextAsync(Services.Platform, "Export prediction", $"{Stem()}-prediction.csv", file.PredictionCsv());
        }
        else if (file.Mode == BioMode.Contacts)
        {
            await Exporter.SaveTextAsync(Services.Platform, "Export contacts", $"{Stem()}-contacts.csv", file.ContactsCsv());
        }
        else if (file.Mode == BioMode.Likelihood)
        {
            await Exporter.SaveTextAsync(Services.Platform, "Export likelihood", $"{Stem()}-likelihood.csv", file.LikelihoodCsv());
        }
        else if (file.Mode == BioMode.Scan)
        {
            await Exporter.SaveTextAsync(Services.Platform, "Export scores", $"{Stem()}-{(file.Grid is null ? "variants" : "scan")}.csv", file.ScoresCsv());
        }
        else
        {
            await ExportVectorAsync();
        }
    }

    /// <summary>Cancels the queued and running runs.</summary>
    [RelayCommand]
    private void Cancel() => Queue.CancelAll();

    private static ParameterPanelViewModel<BioVariantScoringOptions> CreateParameters(StudioServices services)
    {
        ParameterViewModel[] parameters =
        [
            new ChoiceParameterViewModel("method", "Scoring",
                "Masked marginals mask each scored position (one pass per position; the most accurate). Wild-type marginals read every score from one pass over the unmasked sequence (fastest).",
                [new ParameterChoice(MaskedMarginal, "Masked marginals"), new ParameterChoice(WildTypeMarginal, "Wild-type marginals")], MaskedMarginal),
        ];
        return new ParameterPanelViewModel<BioVariantScoringOptions>(services.Pages, "bio", parameters, panel => new BioVariantScoringOptions
        {
            // Causal models ignore the choice (ScanAsync scores them by log-likelihood ratios).
            Method = panel.GetChoice("method") == WildTypeMarginal ? BioVariantScoring.WildTypeMarginal : BioVariantScoring.MaskedMarginal,
        });
    }
}
