using Sharplight.Embeddings;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Classification;

/// <summary>
/// The built-in <see cref="ITextClassifier"/> and <see cref="IZeroShotTextClassifier"/>: runs the <see cref="WellKnown.ClassifyGraph"/> of a
/// bidirectional encoder with a sequence classification head on packed sequences (one text or one pair per sequence) and turns the
/// [sequences, labels] logits into label scores.
/// </summary>
internal sealed class TextClassifierClient : ITextClassifier, IZeroShotTextClassifier
{
    private readonly TaskModel _model;
    private readonly PackedBatchRunner _runner;
    private readonly ITokenizer _tokenizer;
    private readonly EncoderInputLayout _layout;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly string[] _labels;

    /// <summary>Compiles the classify graph of <paramref name="model"/> onto its devices.</summary>
    /// <param name="model">The model.</param>
    /// <param name="kind">The kind the client is created for (<see cref="ModelKinds.TextClassification"/> or <see cref="ModelKinds.ZeroShotClassification"/>).</param>
    /// <exception cref="NotSupportedException">The model has no sequence classification head, or is a decoder.</exception>
    public TextClassifierClient(TaskModel model, string kind = ModelKinds.TextClassification)
    {
        _model = model;
        var def = model.Definition;
        if (!IsClassifier(def))
        {
            throw new NotSupportedException($"Model '{def.Name}' ({def.Architecture}) has no sequence classification head ('{WellKnown.ClassifyGraph}' graph of a bidirectional encoder).");
        }

        _tokenizer = model.CreateTokenizer();
        _layout = new EncoderInputLayout(def, _tokenizer);
        _runner = TextEmbedderClient.Compile(model, WellKnown.ClassifyGraph, WellKnown.LogitsOutput);
        _labels = ClassifierLabels.Read(def, _runner.OutputWidth);
        EntailmentIndex = FindEntailment(_labels);
        MaxSequenceLength = EncoderLoadDefaults.ResolveMaxLength(def, 0, model.Options.MaxBatchTokens);
        Metadata = new TaskClientMetadata(kind, def.Name, def.Architecture);
    }

    public TaskClientMetadata Metadata { get; }

    public IReadOnlyList<string> Labels => _labels;

    public int MaxSequenceLength { get; }

    /// <summary>The index of the NLI head's entailment label, or -1 when it has none.</summary>
    internal int EntailmentIndex { get; }

    /// <summary>Whether <paramref name="def"/> has a sequence classification head this client reads (decoders' classify graphs are vocabulary logits).</summary>
    internal static bool IsClassifier(ModelDefinition def)
        => def.Graphs.ContainsKey(WellKnown.ClassifyGraph) && !def.Property(WellKnown.CausalAttention, false);

    /// <summary>Whether <paramref name="def"/> is an NLI classifier: a sequence classifier with an "entailment" label.</summary>
    internal static bool IsNli(ModelDefinition def)
        => IsClassifier(def) && def.SourceMetadata.TryGetValue(CanonicalKeys.ClassifierLabels, out var v) && v is string[] labels && FindEntailment(labels) >= 0
           && labels.Length >= 2;

    // The zero-shot pipeline's entailment_id: the first label starting with "entail" (case-insensitive).
    private static int FindEntailment(IReadOnlyList<string> labels)
    {
        for (int i = 0; i < labels.Count; i++)
        {
            if (labels[i].StartsWith("entail", StringComparison.OrdinalIgnoreCase))
            {
                return i;
            }
        }

        return -1;
    }

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : serviceKey is null && serviceType.IsInstanceOfType(_tokenizer) ? _tokenizer : null;

    /// <inheritdoc/>
    /// <remarks>Classifies one short text (#1468): the first run of the graph happens at load.</remarks>
    public Task PrepareAsync(CancellationToken cancellationToken = default)
        => ClassifyAsync(["warm-up"], null, cancellationToken);

    /// <summary>The model input of one text.</summary>
    internal PackedSequence Encode(string text, bool truncate)
    {
        var a = _tokenizer.Encode(text, addSpecial: false, parseSpecial: false);
        int room = MaxSequenceLength - _layout.SingleSpecials;
        if (a.Length > room)
        {
            if (!truncate)
            {
                throw new ArgumentException($"The text has {a.Length + _layout.SingleSpecials} tokens; the model accepts at most {MaxSequenceLength}.");
            }

            a = a[..Math.Max(0, room)];
        }

        return _layout.Single(a);
    }

    /// <summary>The model input of one pair.</summary>
    internal PackedSequence Encode(string text, string pair, bool truncate, bool firstOnly = false)
        => _layout.Pair(_tokenizer.Encode(text, addSpecial: false, parseSpecial: false), _tokenizer.Encode(pair, addSpecial: false, parseSpecial: false),
            MaxSequenceLength, truncate, firstOnly);

    public Task<IReadOnlyList<TextClassificationResult>> ClassifyAsync(IReadOnlyList<string> texts, TextClassificationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(texts);
        cancellationToken.ThrowIfCancellationRequested();
        options ??= new TextClassificationOptions();
        return BackgroundCompute.RunAsync(_gate, () => Classify([.. texts.Select(t => Encode(t ?? throw new ArgumentNullException(nameof(texts)), options.Truncate))], options), cancellationToken);
    }

    public Task<IReadOnlyList<TextClassificationResult>> ClassifyPairsAsync(IReadOnlyList<string> texts, IReadOnlyList<string> pairs, TextClassificationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(texts);
        ArgumentNullException.ThrowIfNull(pairs);
        if (texts.Count != pairs.Count)
        {
            throw new ArgumentException($"{texts.Count} texts but {pairs.Count} pairs.", nameof(pairs));
        }

        cancellationToken.ThrowIfCancellationRequested();
        options ??= new TextClassificationOptions();
        return BackgroundCompute.RunAsync(_gate, () => Classify(
            [.. texts.Select((t, i) => Encode(t ?? throw new ArgumentNullException(nameof(texts)), pairs[i] ?? throw new ArgumentNullException(nameof(pairs)), options.Truncate))],
            options), cancellationToken);
    }

    private IReadOnlyList<TextClassificationResult> Classify(List<PackedSequence> sequences, TextClassificationOptions options)
    {
        if (sequences.Count == 0)
        {
            return [];
        }

        var scoring = ClassifierLabels.Resolve(_model.Definition, _labels.Length, options.Scoring);
        var rows = _runner.Run(sequences);
        var results = new TextClassificationResult[rows.Length];
        for (int i = 0; i < rows.Length; i++)
        {
            var scores = ClassifierLabels.Score(rows[i], scoring);
            results[i] = new TextClassificationResult(ClassifierLabels.Rank(_labels, rows[i], scores, options.TopK), sequences[i].Tokens.Length);
        }

        return results;
    }

    /// <summary>The raw [labels] logits of every sequence (tests).</summary>
    internal float[][] Logits(IReadOnlyList<PackedSequence> sequences) => _runner.Run(sequences);

    Task<IReadOnlyList<TextClassificationResult>> IZeroShotTextClassifier.ClassifyAsync(IReadOnlyList<string> texts, IReadOnlyList<string> candidateLabels, ZeroShotClassificationOptions? options, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(texts);
        ArgumentNullException.ThrowIfNull(candidateLabels);
        if (candidateLabels.Count == 0 || candidateLabels.Any(string.IsNullOrWhiteSpace))
        {
            throw new ArgumentException("Zero-shot classification needs at least one candidate label, none of them empty.", nameof(candidateLabels));
        }

        if (EntailmentIndex < 0)
        {
            throw new NotSupportedException($"Model '{_model.Definition.Name}' has no entailment label ({string.Join(", ", _labels)}); zero-shot classification needs an NLI model.");
        }

        options ??= new ZeroShotClassificationOptions();
        if (!options.HypothesisTemplate.Contains("{}", StringComparison.Ordinal))
        {
            throw new ArgumentException("The hypothesis template has no '{}' for the label.", nameof(options));
        }

        cancellationToken.ThrowIfCancellationRequested();
        var hypotheses = candidateLabels.Select(l => options.HypothesisTemplate.Replace("{}", l, StringComparison.Ordinal)).ToArray();
        return BackgroundCompute.RunAsync(_gate, () => ZeroShot(texts, candidateLabels, hypotheses, options), cancellationToken);
    }

    private IReadOnlyList<TextClassificationResult> ZeroShot(IReadOnlyList<string> texts, IReadOnlyList<string> candidates, string[] hypotheses, ZeroShotClassificationOptions options)
    {
        var sequences = new List<PackedSequence>(texts.Count * hypotheses.Length);
        foreach (var text in texts)
        {
            ArgumentNullException.ThrowIfNull(text, nameof(texts));
            var premise = _tokenizer.Encode(text, addSpecial: false, parseSpecial: false);
            foreach (var hypothesis in hypotheses)
            {
                sequences.Add(_layout.Pair(premise, _tokenizer.Encode(hypothesis, addSpecial: false, parseSpecial: false), MaxSequenceLength, options.Truncate, firstOnly: true));
            }
        }

        var rows = sequences.Count == 0 ? [] : _runner.Run(sequences);
        int entail = EntailmentIndex;
        int contradiction = entail == 0 ? _labels.Length - 1 : 0;
        bool multi = options.MultiLabel || hypotheses.Length == 1;
        var results = new TextClassificationResult[texts.Count];
        for (int t = 0; t < texts.Count; t++)
        {
            var logits = new float[hypotheses.Length];
            var scores = new float[hypotheses.Length];
            int tokens = 0;
            for (int c = 0; c < hypotheses.Length; c++)
            {
                var row = rows[t * hypotheses.Length + c];
                tokens += sequences[t * hypotheses.Length + c].Tokens.Length;
                logits[c] = row[entail];
                if (multi)
                {
                    Span<float> pair = [row[contradiction], row[entail]];
                    ClassifierLabels.Softmax(pair, pair);
                    scores[c] = pair[1];
                }
            }

            if (!multi)
            {
                ClassifierLabels.Softmax(logits, scores);
            }

            results[t] = new TextClassificationResult(ClassifierLabels.Rank(candidates, logits, scores, 0), tokens);
        }

        return results;
    }

    public void Dispose()
    {
        _runner.Dispose();
        _gate.Dispose();
    }
}
