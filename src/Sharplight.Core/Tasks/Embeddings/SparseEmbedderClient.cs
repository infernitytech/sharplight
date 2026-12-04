using System.Runtime.InteropServices;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tensors;
using Sharplight.Tokenizers;

namespace Sharplight.Embeddings;

/// <summary>
/// The built-in <see cref="ISparseEmbedder"/>: runs the model's <see cref="WellKnown.SparseEmbedGraph"/> (masked-LM logits, max-pooled per
/// sequence and activated in the graph) and keeps the non-zero weights. Batches hold at most <see cref="MaxBatchTokens"/> tokens, because the
/// graph materializes the logits of every token over the whole vocabulary. Graphs with a per-position top-k
/// (<see cref="CanonicalKeys.SparsePositionTopK"/>) emit each token's best logits, which are activated, folded
/// (<see cref="WellKnown.SparseFoldIndexWeight"/>) and max-pooled here, without the prompt rows unless <see cref="CanonicalKeys.SparsePoolPrompt"/>.
/// Queries (<see cref="SparseEmbeddingOptions.InputType"/>) of models with <see cref="WellKnown.SparseQueryWeight"/> skip the model: their tokens
/// (no special tokens) weighted by that table. Texts get the model's "query" / "document" prompt.
/// </summary>
internal sealed class SparseEmbedderClient : ISparseEmbedder
{
    /// <summary>Most tokens per pass: 2048 × a 30K vocabulary is 250 MB of f32 logits.</summary>
    internal const int MaxBatchTokens = 2048;

    private readonly TaskModel _model;
    private readonly PackedBatchRunner _runner;
    private readonly ITokenizer _tokenizer;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly IReadOnlyDictionary<string, string> _prompts;
    private readonly float[]? _queryWeights;
    private readonly int[]? _fold;
    private readonly int _topK;
    private readonly int _logs;
    private readonly float _shift;
    private readonly float _sigma;
    private readonly bool _poolPrompt;
    private readonly bool _textSpace;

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

        var md = def.SourceMetadata;
        _tokenizer = model.CreateTokenizer();
        _prompts = TextEmbedderClient.ParsePrompts(md);
        _topK = Read(md, CanonicalKeys.SparsePositionTopK, 0);
        _shift = Read(md, CanonicalKeys.SparseLogitShift, 0f);
        _sigma = Read(md, CanonicalKeys.SparseLogitScale, 1f);
        _poolPrompt = Read(md, CanonicalKeys.SparsePoolPrompt, true);
        _textSpace = Read(md, CanonicalKeys.SparseTextPrefixSpace, false);
        _logs = Architectures.SparseHead.LogSteps(Read(md, CanonicalKeys.SparseActivation, "log1p_relu"));
        if (!_poolPrompt && _topK == 0)
        {
            throw new NotSupportedException($"Model '{def.Name}': {CanonicalKeys.SparsePoolPrompt} = false needs {CanonicalKeys.SparsePositionTopK}.");
        }

        _runner = TextEmbedderClient.Compile(model, WellKnown.SparseEmbedGraph, WellKnown.SparseEmbeddingsOutput, MaxBatchTokens);
        MaxSequenceLength = EncoderLoadDefaults.ResolveMaxLength(def, 0, _runner.MaxBatchTokens);
        VocabularySize = _topK > 0 ? VocabularyOf(def) : _runner.OutputWidth;
        if (def.Weights.TryGetValue(WellKnown.SparseQueryWeight, out var query))
        {
            _queryWeights = Architectures.WeightConversions.ReadFloats(query);
        }

        if (def.Weights.TryGetValue(WellKnown.SparseFoldIndexWeight, out var fold))
        {
            _fold = ReadIndices(fold);
        }

        Metadata = new TaskClientMetadata(ModelKinds.SparseEmbedding, def.Name, def.Architecture);
    }

    public TaskClientMetadata Metadata { get; }

    public int VocabularySize { get; }

    public int MaxSequenceLength { get; }

    private static T Read<T>(IReadOnlyDictionary<string, object> md, string key, T fallback)
        => md.TryGetValue(key, out var v) && v is not null ? (T)Convert.ChangeType(v, typeof(T), System.Globalization.CultureInfo.InvariantCulture) : fallback;

    private static int VocabularyOf(ModelDefinition def)
    {
        var w = def.Weights.TryGetValue("mlm_head.decoder.weight", out var decoder) ? decoder : def.Weights["token_embedding.weight"];
        return (int)w.Shape[0].Fixed;
    }

    private static int[] ReadIndices(WeightInfo w)
    {
        using var buffer = w.ReadPooled();
        ReadOnlySpan<byte> bytes = buffer.Span;
        if (w.Type == DataType.I64)
        {
            var longs = MemoryMarshal.Cast<byte, long>(bytes);
            var ints = new int[longs.Length];
            for (int i = 0; i < longs.Length; i++)
            {
                ints[i] = (int)longs[i];
            }

            return ints;
        }

        if (w.Type == DataType.I32)
        {
            return MemoryMarshal.Cast<byte, int>(bytes).ToArray();
        }

        return [.. Architectures.WeightConversions.ReadFloats(w).Select(v => (int)v)];
    }

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : serviceKey is null && serviceType.IsInstanceOfType(_tokenizer) ? _tokenizer : null;

    /// <inheritdoc/>
    /// <remarks>Embeds one short text (#1468): the first run of the graph happens at load.</remarks>
    public Task PrepareAsync(CancellationToken cancellationToken = default)
        => EmbedAsync(["warm-up"], null, cancellationToken);

    public ITokenizer Tokenizer => _tokenizer;

    /// <summary>Token ids of one input as the model sees it (prompt, special tokens, truncation; runs on the calling thread).</summary>
    /// <param name="text">The input text.</param>
    /// <param name="options">Query or document and truncation, or <see langword="null"/> for the defaults.</param>
    /// <returns>The token ids.</returns>
    internal int[] Tokenize(string text, SparseEmbeddingOptions? options = null) => Prepare(text, options).Tokens;

    // The tokens of one input and the rows [first, first + count) of its prompt.
    private (int[] Tokens, int PromptFirst, int PromptRows) Prepare(string text, SparseEmbeddingOptions? options)
    {
        ArgumentNullException.ThrowIfNull(text);
        bool query = options?.InputType == EmbeddingInputType.Query;
        bool truncate = options?.Truncate ?? true;
        string prompt = TextEmbedderClient.PromptName(_prompts, options?.InputType ?? EmbeddingInputType.Document) is { } name ? _prompts[name] : "";
        if (_textSpace && !text.StartsWith(' '))
        {
            text = " " + text;
        }

        if (query && _queryWeights is not null)
        {
            // Inference-free queries: the tokenizer alone, without special tokens.
            return (Fit(_tokenizer.Encode(prompt + text, addSpecial: false), 0, truncate), 0, 0);
        }

        bool bos = _tokenizer.AddBos && _tokenizer.BosId is not null;
        bool eos = _tokenizer.AddEos && _tokenizer.EosId is not null;
        int specials = (bos ? 1 : 0) + (eos ? 1 : 0);
        int[] promptIds = _poolPrompt || prompt.Length == 0 ? [] : _tokenizer.Encode(prompt, addSpecial: false);
        var body = Fit(_tokenizer.Encode(_poolPrompt ? prompt + text : text, addSpecial: false), specials + promptIds.Length, truncate);
        int[] r = new int[body.Length + promptIds.Length + specials];
        int i = 0;
        if (bos)
        {
            r[i++] = _tokenizer.BosId!.Value;
        }

        int promptFirst = i;
        promptIds.CopyTo(r, i);
        body.CopyTo(r, i + promptIds.Length);
        if (eos)
        {
            r[^1] = _tokenizer.EosId!.Value;
        }

        return (r, promptFirst, promptIds.Length);
    }

    private int[] Fit(int[] body, int reserved, bool truncate)
    {
        if (body.Length + reserved <= MaxSequenceLength)
        {
            return body;
        }

        if (!truncate)
        {
            throw new ArgumentException($"Input has {body.Length + reserved} tokens; the model accepts at most {MaxSequenceLength}.");
        }

        return body[..Math.Max(0, MaxSequenceLength - reserved)];
    }

    public Task<SparseEmbeddingResult> EmbedAsync(IReadOnlyList<string> texts, SparseEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(texts);
        cancellationToken.ThrowIfCancellationRequested();
        var seqs = texts.Select(t => Prepare(t ?? throw new ArgumentNullException(nameof(texts)), options)).ToList();
        if (options?.InputType == EmbeddingInputType.Query && _queryWeights is { } weights)
        {
            var vectors = seqs.Select(s => StaticVector(s.Tokens, weights, options.MaxEntries)).ToArray();
            return Task.FromResult(new SparseEmbeddingResult(vectors, [.. seqs.Select(s => s.Tokens.Length)]));
        }

        if (seqs.Any(s => s.Tokens.Length == 0))
        {
            throw new ArgumentException("An input has no tokens.");
        }

        return BackgroundCompute.RunAsync(_gate, () =>
        {
            var rows = _runner.Run([.. seqs.Select(s => new PackedSequence(s.Tokens))]);
            var vectors = new SparseVector[rows.Length];
            for (int i = 0; i < rows.Length; i++)
            {
                vectors[i] = SparseVector.FromDense(_topK > 0 ? PoolTopK(rows[i], seqs[i].Tokens.Length, seqs[i].PromptFirst, seqs[i].PromptRows) : rows[i], options?.MaxEntries);
            }

            return new SparseEmbeddingResult(vectors, [.. seqs.Select(s => s.Tokens.Length)]);
        }, cancellationToken);
    }

    // sentence-transformers' SparseStaticEmbedding: every distinct token gets its table weight.
    private SparseVector StaticVector(int[] tokens, float[] weights, int? maxEntries)
    {
        var dense = new float[VocabularySize];
        foreach (int t in tokens)
        {
            if ((uint)t < (uint)weights.Length)
            {
                dense[t] = weights[t];
            }
        }

        return SparseVector.FromDense(dense, maxEntries);
    }

    // Rows of [k values | k indices] per token: activate, fold, max over the rows outside the prompt.
    private float[] PoolTopK(float[] rows, int length, int promptFirst, int promptRows)
    {
        var dense = new float[VocabularySize];
        int width = 2 * _topK;
        for (int r = 0; r < length; r++)
        {
            if (!_poolPrompt && r >= promptFirst && r < promptFirst + promptRows)
            {
                continue;
            }

            var row = rows.AsSpan(r * width, width);
            for (int j = 0; j < _topK; j++)
            {
                float w = MathF.Max(0, (row[j] - _shift) / _sigma);
                for (int l = 0; l < _logs; l++)
                {
                    w = MathF.Log(1 + w);
                }

                if (w <= 0)
                {
                    continue;
                }

                int index = (int)row[_topK + j];
                if (_fold is not null)
                {
                    index = _fold[index];
                }

                dense[index] = MathF.Max(dense[index], w);
            }
        }

        return dense;
    }

    public void Dispose()
    {
        _runner.Dispose();
        _gate.Dispose();
    }
}
