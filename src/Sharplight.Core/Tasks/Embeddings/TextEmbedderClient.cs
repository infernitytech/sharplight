using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tensors;
using Sharplight.Tokenizers;

namespace Sharplight.Embeddings;

/// <summary>
/// The built-in <see cref="ITextEmbedder"/>: runs the model's <see cref="WellKnown.EmbedGraph"/> (a packed-sequence graph built by the
/// decoder and encoder adapters) over batches of tokenized inputs; outputs are pooled and normalized by the graph as the model declares.
/// </summary>
internal sealed class TextEmbedderClient : ITextEmbedder
{
    /// <summary>Most sequences per forward pass.</summary>
    internal const int MaxBatchSequences = 256;

    private readonly TaskModel _model;
    private readonly PackedBatchRunner _runner;
    private readonly ITokenizer _tokenizer;
    private readonly bool _normalized;
    private readonly string _pooling;
    private readonly string? _defaultPrompt;
    private readonly SemaphoreSlim _gate = new(1, 1);

    /// <summary>Compiles the embed graph of <paramref name="model"/> onto its devices.</summary>
    /// <exception cref="NotSupportedException">The model has no embed graph.</exception>
    public TextEmbedderClient(TaskModel model)
    {
        _model = model;
        var def = model.Definition;
        if (!def.Graphs.ContainsKey(WellKnown.EmbedGraph))
        {
            throw new NotSupportedException($"Model '{def.Name}' ({def.Architecture}) has no '{WellKnown.EmbedGraph}' graph and cannot produce embeddings.");
        }

        _tokenizer = model.CreateTokenizer();
        // The model's longest input, beyond the batch tokens when longer (#2707): such an input runs in a pass of its own.
        MaxSequenceLength = EncoderLoadDefaults.ResolveSequenceLength(def, model.Options);
        _runner = Compile(model, WellKnown.EmbedGraph, WellKnown.EmbeddingsOutput, longest: MaxSequenceLength);
        Dimensions = _runner.OutputWidth;
        _pooling = def.Property(WellKnown.EmbeddingPooling, "cls");
        _normalized = def.Property(WellKnown.EmbeddingNormalize, false);
        Prompts = ParsePrompts(def.SourceMetadata);
        _defaultPrompt = def.SourceMetadata.TryGetValue(CanonicalKeys.EmbeddingDefaultPrompt, out var dp) ? dp as string : null;
        Metadata = new TaskClientMetadata(ModelKinds.TextEmbedding, def.Name, def.Architecture);
    }

    public TaskClientMetadata Metadata { get; }

    public int Dimensions { get; }

    public int MaxSequenceLength { get; }

    public IReadOnlyDictionary<string, string> Prompts { get; }

    /// <summary>The compiled packed-sequence graph.</summary>
    internal PackedBatchRunner Runner => _runner;

    /// <summary>
    /// Compiles a packed-sequence graph of <paramref name="model"/> for its batch settings (<see cref="TaskLoadOptions.MaxBatchTokens"/> rows), or for
    /// <paramref name="longest"/> rows when longer (batches of several sequences still fill up to the batch tokens, <see cref="PackedBatchRunner.PackTokens"/>).
    /// </summary>
    /// <param name="model">The model.</param>
    /// <param name="graph">The packed-sequence graph.</param>
    /// <param name="output">The output read back.</param>
    /// <param name="maxTokens">Rows per batch when positive and below the load options' (graphs with very wide outputs, such as SPLADE's vocabulary logits).</param>
    /// <param name="prepare">Edits the graph before it is compiled (<see cref="TextRerankerClient.HalfAttentionProducts"/>), or null.</param>
    /// <param name="longest">The longest sequence a pass of its own takes when above the batch rows (#2707), or 0.</param>
    internal static PackedBatchRunner Compile(TaskModel model, string graph, string output, int maxTokens = 0, Func<Graph.ComputeGraph, Graph.ComputeGraph>? prepare = null,
        int longest = 0)
    {
        maxTokens = maxTokens > 0 ? Math.Min(maxTokens, model.Options.MaxBatchTokens) : model.Options.MaxBatchTokens;
        int rows = Math.Max(maxTokens, longest);
        var source = model.Definition.Graph(graph);
        var compiled = model.Compile(prepare is null ? source : prepare(source), new Dictionary<string, long> { [WellKnown.SequenceSymbol] = MaxBatchSequences },
            rows, contextLength: 1);
        try
        {
            return PackedBatchRunner.Create(compiled, output, rows, MaxBatchSequences, packTokens: maxTokens);
        }
        catch
        {
            compiled.Dispose();
            throw;
        }
    }

    /// <summary>
    /// The footprint of a text embedder's or reranker's packed graph <paramref name="graph"/> as <see cref="Compile"/> compiles it (#2707): its rows are the
    /// batch tokens or the model's longest input when longer, so a long-context embedder (Qwen3-Embedding: 32,768) counts the activations of its longest
    /// pass; null when the model has no such graph.
    /// </summary>
    /// <param name="model">The model, loaded with or without devices.</param>
    /// <param name="graph">The packed-sequence graph (<see cref="WellKnown.EmbedGraph"/> or <see cref="WellKnown.ClassifyGraph"/>).</param>
    internal static Runtime.ModelFootprint? EstimateFootprint(TaskModel model, string graph)
    {
        var def = model.Definition;
        if (!def.Graphs.ContainsKey(graph))
        {
            return null;
        }

        int rows = EncoderLoadDefaults.PassRows(model.Options, EncoderLoadDefaults.ResolveSequenceLength(def, model.Options));
        return new GraphFootprint(model).HoldGraph(def.Graph(graph), new Dictionary<string, long> { [WellKnown.SequenceSymbol] = MaxBatchSequences }, rows, 1).Total;
    }

    internal static IReadOnlyDictionary<string, string> ParsePrompts(IReadOnlyDictionary<string, object> md)
    {
        var d = new Dictionary<string, string>(StringComparer.Ordinal);
        if (md.TryGetValue(CanonicalKeys.EmbeddingPrompts, out var v) && v is System.Collections.IEnumerable e and not string)
        {
            foreach (var o in e)
            {
                if (o?.ToString() is { } s && s.IndexOf('=') is var i and > 0)
                {
                    d[s[..i]] = s[(i + 1)..];
                }
            }
        }

        return d;
    }

    public object? GetService(Type serviceType, object? serviceKey = null)
        => TaskServices.Resolve(serviceType, serviceKey, _model, _tokenizer);

    /// <inheritdoc/>
    /// <remarks>Embeds one short text (#1468): the first run of the embed graph (CPU weight pages, host code paths, GPU pipelines) happens at load.</remarks>
    public async Task PrepareAsync(CancellationToken cancellationToken = default)
    {
        using var warmUp = await EmbedAsync(["warm-up"], null, cancellationToken).ConfigureAwait(false);
    }

    public ITokenizer Tokenizer => _tokenizer;

    /// <summary>
    /// The model's prompt for queries or documents: "query", or "document" else "passage", when the model defines it; else
    /// <see langword="null"/>.
    /// </summary>
    /// <param name="prompts">The model's prompts.</param>
    /// <param name="inputType">Query or document, or <see langword="null"/>.</param>
    internal static string? PromptName(IReadOnlyDictionary<string, string> prompts, EmbeddingInputType? inputType) => inputType switch
    {
        EmbeddingInputType.Query => prompts.ContainsKey("query") ? "query" : null,
        EmbeddingInputType.Document => prompts.ContainsKey("document") ? "document" : prompts.ContainsKey("passage") ? "passage" : null,
        _ => null,
    };

    /// <summary>Token ids of one input as the model sees it: prompt, special tokens, truncation (runs on the calling thread).</summary>
    /// <param name="text">The input text.</param>
    /// <param name="options">The prompt and truncation, or <see langword="null"/> for the defaults.</param>
    /// <returns>The token ids.</returns>
    internal int[] Tokenize(string text, TextEmbeddingOptions? options = null)
    {
        options ??= new TextEmbeddingOptions();
        string prefix = (options.Prompt ?? PromptName(Prompts, options.InputType) ?? _defaultPrompt) is { } name
            ? Prompts.TryGetValue(name, out var p) ? p : throw new ArgumentException($"The model has no prompt named '{name}' (available: {string.Join(", ", Prompts.Keys)}).")
            : "";
        var body = _tokenizer.Encode(prefix + text, addSpecial: false);
        return WithSpecials(body, options.Truncate);
    }

    private int[] WithSpecials(int[] body, bool truncate)
    {
        bool bos = _tokenizer.AddBos && _tokenizer.BosId is not null;
        bool eos = _tokenizer.AddEos && _tokenizer.EosId is not null;
        int room = MaxSequenceLength - (bos ? 1 : 0) - (eos ? 1 : 0);
        if (body.Length > room)
        {
            if (!truncate)
            {
                throw new ArgumentException($"Input has {body.Length + MaxSequenceLength - room} tokens; the model accepts at most {MaxSequenceLength}.");
            }

            body = body[..Math.Max(0, room)];
        }
        var r = new int[body.Length + (bos ? 1 : 0) + (eos ? 1 : 0)];
        int i = 0;
        if (bos)
        {
            r[i++] = _tokenizer.BosId!.Value;
        }

        body.CopyTo(r, i);
        i += body.Length;
        if (eos)
        {
            r[i] = _tokenizer.EosId!.Value;
        }

        return r;
    }

    /// <summary>The model emits one pooled vector per text (not pooling "none"), so <see cref="EmbedIntoAsync"/> works (the C API checks it, #1531).</summary>
    internal bool OneVectorPerText => _pooling != "none";

    public Task<TextEmbeddingResult> EmbedAsync(IReadOnlyList<string> texts, TextEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(texts);
        cancellationToken.ThrowIfCancellationRequested();
        options ??= new TextEmbeddingOptions();
        var seqs = TokenizeAll(texts, options);
        return BackgroundCompute.RunAsync(_gate, () => EmbedSequences(seqs, options), cancellationToken);
    }

    /// <inheritdoc/>
    /// <remarks>Each forward pass reads its output rows straight into <paramref name="destination"/> (a <see cref="TextEmbeddingOptions.Dimensions"/> cut goes through one pooled scratch block).</remarks>
    public Task<IReadOnlyList<int>> EmbedIntoAsync(IReadOnlyList<string> texts, Memory<float> destination, TextEmbeddingOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(texts);
        cancellationToken.ThrowIfCancellationRequested();
        options ??= new TextEmbeddingOptions();
        int dims = OutputDimensions(options);
        if (_pooling == "none")
        {
            throw new NotSupportedException("The model emits one vector per token (pooling \"none\"); use EmbedAsync.");
        }

        if (destination.Length != (long)texts.Count * dims)
        {
            throw new ArgumentException($"The destination holds {destination.Length} floats; {texts.Count} vectors of {dims} take {(long)texts.Count * dims}.", nameof(destination));
        }

        var seqs = TokenizeAll(texts, options);
        return BackgroundCompute.RunAsync<IReadOnlyList<int>>(_gate, () =>
        {
            EmbedSequencesInto(seqs, dims, destination.Span);
            return TokenCounts(seqs);
        }, cancellationToken);
    }

    public Task<TextEmbeddingResult> EmbedTokensAsync(IReadOnlyList<IReadOnlyList<int>> tokens, TextEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        cancellationToken.ThrowIfCancellationRequested();
        options ??= new TextEmbeddingOptions();
        var seqs = new PackedSequence[tokens.Count];
        for (int i = 0; i < tokens.Count; i++)
        {
            var t = tokens[i].ToArray();
            if (t.Length == 0)
            {
                throw new ArgumentException($"Input {i} is empty.");
            }

            if (t.Length > MaxSequenceLength)
            {
                if (!options.Truncate)
                {
                    throw new ArgumentException($"Input {i} has {t.Length} tokens; the model accepts at most {MaxSequenceLength}.");
                }

                t = t[..MaxSequenceLength];
            }
            foreach (int id in t)
            {
                if ((uint)id >= (uint)_tokenizer.VocabSize)
                {
                    throw new ArgumentException($"Input {i}: token id {id} is outside the vocabulary.");
                }
            }

            seqs[i] = new PackedSequence(t);
        }
        return BackgroundCompute.RunAsync(_gate, () => EmbedSequences(seqs, options), cancellationToken);
    }

    /// <summary>Tokenizes and embeds on the calling thread (no gate; the caller serializes): the body of <see cref="EmbedAsync"/>, for allocation tests.</summary>
    internal TextEmbeddingResult Embed(IReadOnlyList<string> texts, TextEmbeddingOptions? options = null)
    {
        options ??= new TextEmbeddingOptions();
        return EmbedSequences(TokenizeAll(texts, options), options);
    }

    private PackedSequence[] TokenizeAll(IReadOnlyList<string> texts, TextEmbeddingOptions options)
    {
        var seqs = new PackedSequence[texts.Count];
        for (int i = 0; i < seqs.Length; i++)
        {
            seqs[i] = new PackedSequence(Tokenize(texts[i], options));
        }

        return seqs;
    }

    private static int[] TokenCounts(PackedSequence[] seqs)
    {
        var counts = new int[seqs.Length];
        for (int i = 0; i < seqs.Length; i++)
        {
            counts[i] = seqs[i].Tokens.Length;
        }

        return counts;
    }

    // The length of the vectors a request gets: its Dimensions cut, else the model's.
    private int OutputDimensions(TextEmbeddingOptions options)
    {
        if (options.Dimensions is not int dims)
        {
            return Dimensions;
        }

        if (dims <= 0 || dims > Dimensions)
        {
            throw new ArgumentOutOfRangeException(nameof(options), $"dimensions must be between 1 and {Dimensions}.");
        }

        if (_pooling == "none" && dims != Dimensions)
        {
            throw new NotSupportedException("Dimension truncation needs pooled embeddings.");
        }

        return dims;
    }

    private TextEmbeddingResult EmbedSequences(PackedSequence[] seqs, TextEmbeddingOptions options)
    {
        int dims = OutputDimensions(options);
        var counts = TokenCounts(seqs);
        var lengths = new int[seqs.Length];
        PooledBuffer<float> block;
        if (dims == Dimensions)
        {
            block = _runner.Run(seqs, _model.BufferPool);
            for (int i = 0; i < seqs.Length; i++)
            {
                lengths[i] = _runner.OutputLength(seqs[i]);
            }
        }
        else
        {
            block = _model.BufferPool.Rent<float>(checked(seqs.Length * dims));
            try
            {
                EmbedSequencesInto(seqs, dims, block.Span);
            }
            catch
            {
                block.Dispose();
                throw;
            }

            Array.Fill(lengths, dims);
        }

        return new TextEmbeddingResult(block, lengths, counts);
    }

    // Pooled models: one dims-float vector per sequence, back to back in destination.
    private void EmbedSequencesInto(PackedSequence[] seqs, int dims, Span<float> destination)
    {
        if (dims == Dimensions)
        {
            _runner.Run(seqs, destination);
            return;
        }

        using var full = _runner.Run(seqs, _model.BufferPool);
        var src = full.Span;
        for (int i = 0; i < seqs.Length; i++)
        {
            var v = destination.Slice(i * dims, dims);
            src.Slice(i * Dimensions, dims).CopyTo(v);
            if (_normalized)
            {
                VectorMath.L2Normalize(v);
            }
        }
    }

    public void Dispose()
    {
        _runner.Dispose();
        _gate.Dispose();
    }
}
