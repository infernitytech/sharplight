using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Llm.Embeddings;

/// <summary>
/// The built-in <see cref="ISparseEmbedder"/>: runs the model's <see cref="WellKnown.SparseEmbedGraph"/> (masked-LM logits, max-pooled per
/// sequence and activated in the graph) and keeps the non-zero weights. Batches hold at most <see cref="MaxBatchTokens"/> tokens, because the
/// graph materializes the logits of every token over the whole vocabulary.
/// </summary>
internal sealed class SparseEmbedderClient : ISparseEmbedder
{
    /// <summary>Most tokens per pass: 2048 × a 30K vocabulary is 250 MB of f32 logits.</summary>
    internal const int MaxBatchTokens = 2048;

    private readonly TaskModel _model;
    private readonly PackedBatchRunner _runner;
    private readonly ITokenizer _tokenizer;
    private readonly SemaphoreSlim _gate = new(1, 1);

    /// <summary>Compiles the sparse graph of <paramref name="model"/> onto its devices.</summary>
    /// <exception cref="NotSupportedException">The model has no sparse graph.</exception>
    public SparseEmbedderClient(TaskModel model)
    {
        _model = model;
        var def = model.Definition;
        if (!def.Graphs.ContainsKey(WellKnown.SparseEmbedGraph))
        {
            throw new NotSupportedException($"Model '{def.Name}' ({def.Architecture}) has no '{WellKnown.SparseEmbedGraph}' graph (not a SPLADE model).");
        }

        _tokenizer = model.CreateTokenizer();
        _runner = TextEmbedderClient.Compile(model, WellKnown.SparseEmbedGraph, WellKnown.SparseEmbeddingsOutput, MaxBatchTokens);
        MaxSequenceLength = PackedModelLoadOptions.ResolveMaxLength(def, 0, _runner.MaxBatchTokens);
        VocabularySize = _runner.OutputWidth;
        Metadata = new TaskClientMetadata(ModelKinds.SparseEmbedding, def.Name, def.Architecture);
    }

    public TaskClientMetadata Metadata { get; }

    public int VocabularySize { get; }

    public int MaxSequenceLength { get; }

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : serviceKey is null && serviceType.IsInstanceOfType(_tokenizer) ? _tokenizer : null;

    public string? TokenText(int index) => (uint)index < (uint)VocabularySize ? _tokenizer.TokenString(index) : null;

    public int[] Tokenize(string text, SparseEmbeddingOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(text);
        bool bos = _tokenizer.AddBos && _tokenizer.BosId is not null;
        bool eos = _tokenizer.AddEos && _tokenizer.EosId is not null;
        int specials = (bos ? 1 : 0) + (eos ? 1 : 0);
        var body = _tokenizer.Encode(text, addSpecial: false);
        if (body.Length + specials > MaxSequenceLength)
        {
            if (!(options?.Truncate ?? true))
            {
                throw new ArgumentException($"Input has {body.Length + specials} tokens; the model accepts at most {MaxSequenceLength}.");
            }

            body = body[..Math.Max(0, MaxSequenceLength - specials)];
        }

        int[] r = new int[body.Length + specials];
        int i = 0;
        if (bos)
        {
            r[i++] = _tokenizer.BosId!.Value;
        }

        body.CopyTo(r, i);
        if (eos)
        {
            r[^1] = _tokenizer.EosId!.Value;
        }

        return r;
    }

    public Task<SparseEmbeddingResult> EmbedAsync(IReadOnlyList<string> texts, SparseEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(texts);
        cancellationToken.ThrowIfCancellationRequested();
        var seqs = texts.Select(t => Tokenize(t ?? throw new ArgumentNullException(nameof(texts)), options)).ToList();
        if (seqs.Any(s => s.Length == 0))
        {
            throw new ArgumentException("An input has no tokens.");
        }

        return BackgroundCompute.RunAsync(_gate, () =>
        {
            var rows = _runner.Run([.. seqs.Select(s => new PackedSequence(s))]);
            var vectors = rows.Select(r => SparseVector.FromDense(r, options?.MaxEntries)).ToArray();
            return new SparseEmbeddingResult(vectors, [.. seqs.Select(s => s.Length)]);
        }, cancellationToken);
    }

    public void Dispose()
    {
        _runner.Dispose();
        _gate.Dispose();
    }
}
