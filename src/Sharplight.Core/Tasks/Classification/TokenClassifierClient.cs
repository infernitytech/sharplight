using Sharplight.Embeddings;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Classification;

/// <summary>
/// The built-in <see cref="ITokenClassifier"/>: runs the <see cref="WellKnown.TokenClassifyGraph"/> ([tokens, labels] logits) on packed
/// sequences, one window of a text per sequence, takes the softmax per token, finds the tokens' character offsets
/// (<see cref="TokenOffsets"/>) and merges them into entities (<see cref="TokenEntityAggregation"/>).
/// </summary>
internal sealed class TokenClassifierClient : ITokenClassifier
{
    private readonly TaskModel _model;
    private readonly PackedBatchRunner _runner;
    private readonly ITokenizer _tokenizer;
    private readonly EncoderInputLayout _layout;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly string[] _labels;
    private readonly bool _wordPiece;

    /// <summary>Compiles the token classification graph of <paramref name="model"/> onto its devices.</summary>
    /// <exception cref="NotSupportedException">The model has no token classification head.</exception>
    public TokenClassifierClient(TaskModel model)
    {
        _model = model;
        var def = model.Definition;
        if (!def.Graphs.ContainsKey(WellKnown.TokenClassifyGraph))
        {
            throw new NotSupportedException($"Model '{def.Name}' ({def.Architecture}) has no '{WellKnown.TokenClassifyGraph}' graph (no token classification head).");
        }

        _tokenizer = model.CreateTokenizer();
        _layout = new EncoderInputLayout(def, _tokenizer);
        _runner = TextEmbedderClient.Compile(model, WellKnown.TokenClassifyGraph, WellKnown.LogitsOutput);
        _labels = ClassifierLabels.Read(def, _runner.OutputWidth);
        _wordPiece = def.SourceMetadata.TryGetValue(CanonicalKeys.TokenizerModel, out var tm) && tm as string == "wordpiece";
        MaxSequenceLength = EncoderLoadDefaults.ResolveMaxLength(def, 0, model.Options.MaxBatchTokens);
        Metadata = new TaskClientMetadata(ModelKinds.TokenClassification, def.Name, def.Architecture);
    }

    public TaskClientMetadata Metadata { get; }

    public IReadOnlyList<string> Labels => _labels;

    public int MaxSequenceLength { get; }

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : serviceKey is null && serviceType.IsInstanceOfType(_tokenizer) ? _tokenizer : null;

    /// <inheritdoc/>
    /// <remarks>Classifies the tokens of one short text (#1468): the first run of the graph happens at load.</remarks>
    public Task PrepareAsync(CancellationToken cancellationToken = default)
        => ClassifyAsync(["warm-up"], null, cancellationToken);

    public Task<IReadOnlyList<TokenClassificationResult>> ClassifyAsync(IReadOnlyList<string> texts, TokenClassificationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(texts);
        cancellationToken.ThrowIfCancellationRequested();
        options ??= new TokenClassificationOptions();
        return BackgroundCompute.RunAsync(_gate, () => Classify(texts, options), cancellationToken);
    }

    /// <summary>The softmax label scores of every token of <paramref name="text"/> (special tokens left out) and the tokens read.</summary>
    internal (int[] Tokens, float[][] Scores) TokenScores(string text)
    {
        var tokens = _tokenizer.Encode(text, addSpecial: false, parseSpecial: false);
        var windows = Windows(tokens);
        var rows = windows.Count == 0 ? [] : _runner.Run([.. windows.Select(w => _layout.Single(tokens.AsSpan(w.Start, w.Length)))]);
        return (tokens, Scores(tokens.Length, windows, rows));
    }

    private IReadOnlyList<TokenClassificationResult> Classify(IReadOnlyList<string> texts, TokenClassificationOptions options)
    {
        var encoded = new List<int[]>(texts.Count);
        var windows = new List<(int Text, int Start, int Length)>();
        for (int t = 0; t < texts.Count; t++)
        {
            ArgumentNullException.ThrowIfNull(texts[t], nameof(texts));
            var tokens = _tokenizer.Encode(texts[t], addSpecial: false, parseSpecial: false);
            encoded.Add(tokens);
            windows.AddRange(Windows(tokens).Select(w => (t, w.Start, w.Length)));
        }

        var rows = windows.Count == 0 ? [] : _runner.Run([.. windows.Select(w => _layout.Single(encoded[w.Text].AsSpan(w.Start, w.Length)))]);
        var ignore = options.IgnoreLabels.ToHashSet(StringComparer.Ordinal);
        var results = new TokenClassificationResult[texts.Count];
        int next = 0;
        for (int t = 0; t < texts.Count; t++)
        {
            var tokens = encoded[t];
            int first = next;
            while (next < windows.Count && windows[next].Text == t)
            {
                next++;
            }

            var mine = windows.GetRange(first, next - first).Select(w => (w.Start, w.Length)).ToList();
            var scores = Scores(tokens.Length, mine, rows.AsSpan(first, next - first));
            var spans = TokenOffsets.Find(texts[t], tokens, _tokenizer);
            var scored = new TokenEntityAggregation.ScoredToken[tokens.Length];
            for (int i = 0; i < tokens.Length; i++)
            {
                scored[i] = new TokenEntityAggregation.ScoredToken(i, spans[i].Start, spans[i].End, scores[i], IsSubword(texts[t], tokens[i], spans[i].Start));
            }

            var entities = TokenEntityAggregation.Aggregate(texts[t], scored, _labels, options.Aggregation, ignore);
            results[t] = new TokenClassificationResult(entities, tokens.Length + mine.Count * _layout.SingleSpecials);
        }

        return results;
    }

    // transformers' is_subword: a WordPiece continuation ("##"), else a token that touches the character before it (no space in between).
    private bool IsSubword(string text, int token, int start)
    {
        if (_wordPiece)
        {
            return _tokenizer.TokenString(token) is { } piece && piece.StartsWith("##", StringComparison.Ordinal) && piece.Length > 2;
        }

        return start > 0 && start < text.Length && text[start - 1] != ' ' && text[start] != ' ';
    }

    // Consecutive windows of at most MaxSequenceLength tokens with the specials (an empty text still gets one window).
    private List<(int Start, int Length)> Windows(int[] tokens)
    {
        int room = Math.Max(1, MaxSequenceLength - _layout.SingleSpecials);
        var windows = new List<(int Start, int Length)>();
        for (int start = 0; start < tokens.Length || start == 0; start += room)
        {
            windows.Add((start, Math.Min(room, tokens.Length - start)));
            if (tokens.Length == 0)
            {
                break;
            }
        }

        return windows;
    }

    // Per-token softmax rows of the windows' outputs ([cls] and [sep] rows dropped).
    private float[][] Scores(int count, IReadOnlyList<(int Start, int Length)> windows, ReadOnlySpan<float[]> rows)
    {
        int width = _labels.Length;
        var scores = new float[count][];
        for (int w = 0; w < windows.Count; w++)
        {
            for (int i = 0; i < windows[w].Length; i++)
            {
                var row = new float[width];
                ClassifierLabels.Softmax(rows[w].AsSpan((i + 1) * width, width), row);
                scores[windows[w].Start + i] = row;
            }
        }

        return scores;
    }

    public void Dispose()
    {
        _runner.Dispose();
        _gate.Dispose();
    }
}
