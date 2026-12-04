using System.Globalization;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Embeddings;

/// <summary>
/// The built-in <see cref="IMultiVectorEmbedder"/> (and MaxSim <see cref="ITextReranker"/>): runs the per-token <see cref="WellKnown.EmbedGraph"/>
/// (pooling "none", projected and L2-normalized by the graph) of a model with the <see cref="CanonicalKeys.LateInteractionQueryMarker"/> key.
/// Inputs are [first special token] [marker] text [last special token]; expanded queries are padded with [MASK] to the query length, and their
/// [MASK] rows are only attended to when the model says so (the packed row spans cut them off otherwise).
/// </summary>
internal sealed class MultiVectorEmbedderClient : IMultiVectorEmbedder, ITextReranker
{
    private readonly TaskModel _model;
    private readonly PackedBatchRunner _runner;
    private readonly ITokenizer _tokenizer;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly int _queryMarker, _documentMarker;
    private readonly int? _mask;
    private readonly bool _expand, _attendExpansion;
    private readonly HashSet<int> _skiplist = [];

    /// <summary>Compiles the embed graph of <paramref name="model"/> onto its devices.</summary>
    /// <exception cref="NotSupportedException">The model is not a late-interaction model, or its tokenizer lacks the marker or mask tokens.</exception>
    public MultiVectorEmbedderClient(TaskModel model)
    {
        _model = model;
        var def = model.Definition;
        var md = def.SourceMetadata;
        if (!IsLateInteraction(def))
        {
            throw new NotSupportedException($"Model '{def.Name}' ({def.Architecture}) is not a late-interaction (ColBERT) model.");
        }

        _tokenizer = model.CreateTokenizer();
        _queryMarker = Token(md[CanonicalKeys.LateInteractionQueryMarker] as string ?? "");
        _documentMarker = Token(md.TryGetValue(CanonicalKeys.LateInteractionDocumentMarker, out var dm) ? dm as string ?? "" : "");
        _expand = Flag(md, CanonicalKeys.LateInteractionQueryExpansion, true);
        _attendExpansion = Flag(md, CanonicalKeys.LateInteractionAttendExpansion, false);
        if (_expand)
        {
            _mask = _tokenizer.TokenId("[MASK]") ?? _tokenizer.TokenId("<mask>")
                ?? throw new NotSupportedException("The model expands queries with mask tokens, but its vocabulary has no [MASK] token.");
        }

        if (md.TryGetValue(CanonicalKeys.LateInteractionSkiplist, out var sl) && sl is System.Collections.IEnumerable words and not string)
        {
            foreach (var w in words)
            {
                if (w?.ToString() is { Length: > 0 } word && (_tokenizer.TokenId(word) ?? _tokenizer.Encode(word, addSpecial: false).FirstOrDefault(-1)) is >= 0 and var id)
                {
                    _skiplist.Add(id);
                }
            }
        }

        int limit = EncoderLoadDefaults.ResolveMaxLength(def, 0, model.Options.MaxBatchTokens);
        QueryLength = Math.Min(Int(md, CanonicalKeys.LateInteractionQueryLength, 32), limit);
        DocumentLength = Math.Min(Int(md, CanonicalKeys.LateInteractionDocumentLength, 180), limit);
        _runner = TextEmbedderClient.Compile(model, WellKnown.EmbedGraph, WellKnown.EmbeddingsOutput);
        if (!_runner.PerToken)
        {
            _runner.Dispose();
            throw new NotSupportedException($"Model '{def.Name}': the embed graph pools its output; late interaction needs pooling \"none\".");
        }

        Dimensions = _runner.OutputWidth;
        Metadata = new TaskClientMetadata(ModelKinds.MultiVectorEmbedding, def.Name, def.Architecture);
    }

    /// <summary>Whether <paramref name="def"/> is a late-interaction model this client serves.</summary>
    internal static bool IsLateInteraction(ModelDefinition def)
        => def.Graphs.ContainsKey(WellKnown.EmbedGraph) && def.SourceMetadata.ContainsKey(CanonicalKeys.LateInteractionQueryMarker);

    public TaskClientMetadata Metadata { get; }

    public int Dimensions { get; }

    public int QueryLength { get; }

    public int DocumentLength { get; }

    /// <summary>Longest (query, document) pair: the document length (each is encoded on its own).</summary>
    public int MaxSequenceLength => DocumentLength;

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : serviceKey is null && serviceType.IsInstanceOfType(_tokenizer) ? _tokenizer : null;

    /// <inheritdoc/>
    /// <remarks>Embeds one short text (#1468): the first run of the graph happens at load.</remarks>
    public async Task PrepareAsync(CancellationToken cancellationToken = default)
    {
        using var warmUp = await EmbedAsync(["warm-up"], null, cancellationToken).ConfigureAwait(false);
    }

    public ITokenizer Tokenizer => _tokenizer;

    /// <summary>Token ids of one query or document as the model sees it (marker, special tokens, truncation, query expansion).</summary>
    /// <param name="text">The input text.</param>
    /// <param name="query">True for a query, false for a document.</param>
    /// <param name="options">Truncation, or <see langword="null"/> for the defaults.</param>
    /// <returns>The token ids.</returns>
    internal int[] Tokenize(string text, bool query, MultiVectorEmbeddingOptions? options = null) => Encode(text, query, options).Tokens;

    /// <summary>The model input of one text.</summary>
    private PackedSequence Encode(string text, bool query, MultiVectorEmbeddingOptions? options)
    {
        ArgumentNullException.ThrowIfNull(text);
        bool truncate = options?.Truncate ?? true;
        int length = query ? QueryLength : DocumentLength;
        bool bos = _tokenizer.AddBos && _tokenizer.BosId is not null;
        bool eos = _tokenizer.AddEos && _tokenizer.EosId is not null;
        int specials = 1 + (bos ? 1 : 0) + (eos ? 1 : 0);
        var body = _tokenizer.Encode(text, addSpecial: false);
        if (body.Length + specials > length)
        {
            if (!truncate)
            {
                throw new ArgumentException($"Input has {body.Length + specials} tokens; the model accepts at most {length} for a {(query ? "query" : "document")}.");
            }

            body = body[..Math.Max(0, length - specials)];
        }

        var tokens = new List<int>(query && _expand ? length : body.Length + specials);
        if (bos)
        {
            tokens.Add(_tokenizer.BosId!.Value);
        }

        tokens.Add(query ? _queryMarker : _documentMarker);
        tokens.AddRange(body);
        if (eos)
        {
            tokens.Add(_tokenizer.EosId!.Value);
        }

        int real = tokens.Count;
        if (query && _expand)
        {
            while (tokens.Count < length)
            {
                tokens.Add(_mask!.Value);
            }
        }

        return new PackedSequence([.. tokens], AttendRows: _attendExpansion ? 0 : real);
    }

    public Task<MultiVectorEmbeddingResult> EmbedAsync(IReadOnlyList<string> texts, MultiVectorEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(texts);
        cancellationToken.ThrowIfCancellationRequested();
        bool query = options?.InputType == EmbeddingInputType.Query;
        var seqs = texts.Select(t => Encode(t ?? throw new ArgumentNullException(nameof(texts)), query, options)).ToList();
        return BackgroundCompute.RunAsync(_gate, () => Run(seqs, query), cancellationToken);
    }

    private MultiVectorEmbeddingResult Run(IReadOnlyList<PackedSequence> seqs, bool query)
    {
        var pool = _model.BufferPool;
        var result = new List<MultiVectorEmbedding>(seqs.Count);
        try
        {
            // One block for the whole batch (each pass reads its rows straight into it), then one pooled owner per embedding.
            using var block = _runner.Run(seqs, pool);
            var all = block.Span;
            int offset = 0;
            for (int i = 0; i < seqs.Count; i++)
            {
                var tokens = seqs[i].Tokens;
                var rows = all.Slice(offset, tokens.Length * Dimensions);
                offset += rows.Length;
                if (query || _skiplist.Count == 0)
                {
                    result.Add(new MultiVectorEmbedding(pool.RentCopy<float>(rows), Dimensions, tokens));
                    continue;
                }

                // Documents drop the vectors of skiplist tokens (punctuation).
                var keep = new List<int>(tokens.Length);
                for (int t = 0; t < tokens.Length; t++)
                {
                    if (!_skiplist.Contains(tokens[t]))
                    {
                        keep.Add(t);
                    }
                }

                var values = pool.Rent<float>(keep.Count * Dimensions);
                for (int k = 0; k < keep.Count; k++)
                {
                    rows.Slice(keep[k] * Dimensions, Dimensions).CopyTo(values.Span.Slice(k * Dimensions));
                }

                result.Add(new MultiVectorEmbedding(values, Dimensions, [.. keep.Select(t => tokens[t])]));
            }
        }
        catch
        {
            foreach (var embedding in result)
            {
                embedding.Dispose();
            }

            throw;
        }

        return new MultiVectorEmbeddingResult(result, [.. seqs.Select(s => s.Tokens.Length)]);
    }

    /// <summary>
    /// MaxSim reranking: <see cref="TextRerankingResult.Logits"/> are the MaxSim scores, <see cref="TextRerankingResult.Scores"/> the same divided by the
    /// query's vector count (the mean best cosine, at most 1).
    /// </summary>
    public Task<TextRerankingResult> RerankAsync(string query, IReadOnlyList<string> documents, TextRerankingOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(query);
        ArgumentNullException.ThrowIfNull(documents);
        cancellationToken.ThrowIfCancellationRequested();
        var o = new MultiVectorEmbeddingOptions { Truncate = options?.Truncate ?? true };
        var q = Encode(query, true, o);
        var docs = documents.Select(d => Encode(d ?? throw new ArgumentNullException(nameof(documents)), false, o)).ToList();
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            using var qr = Run([q], query: true);
            using var de = Run(docs, query: false);
            var qe = qr.Embeddings[0];
            var logits = de.Embeddings.Select(d => LateInteraction.MaxSim(qe, d)).ToArray();
            return new TextRerankingResult([.. logits.Select(l => l / Math.Max(1, qe.Count))], logits, [.. de.TokenCounts.Select(c => c + q.Tokens.Length)]);
        }, cancellationToken);
    }

    private int Token(string text)
    {
        if (text.Length == 0)
        {
            throw new NotSupportedException("The late-interaction model names no marker token.");
        }

        if (_tokenizer.TokenId(text) is int id)
        {
            return id;
        }

        var ids = _tokenizer.Encode(text, addSpecial: false, parseSpecial: true);
        return ids.Length == 1 ? ids[0] : throw new NotSupportedException($"The marker '{text}' is not a single token of the model's vocabulary.");
    }

    private static bool Flag(IReadOnlyDictionary<string, object> md, string key, bool fallback)
        => md.TryGetValue(key, out var v) ? Convert.ToBoolean(v, CultureInfo.InvariantCulture) : fallback;

    private static int Int(IReadOnlyDictionary<string, object> md, string key, int fallback)
        => md.TryGetValue(key, out var v) ? Convert.ToInt32(v, CultureInfo.InvariantCulture) : fallback;

    public void Dispose()
    {
        _runner.Dispose();
        _gate.Dispose();
    }
}
