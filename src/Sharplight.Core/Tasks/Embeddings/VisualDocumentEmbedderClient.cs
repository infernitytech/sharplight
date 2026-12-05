using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tokenizers;
using Sharplight.Vision;

namespace Sharplight.Embeddings;

/// <summary>
/// The built-in <see cref="IVisualDocumentEmbedder"/> (and MaxSim <see cref="ITextReranker"/> over texts): the model's vision encoder turns a page
/// image into embedding rows, its <see cref="IMultimodalArchitecture"/> lays them out in the model's image prompt, and the per-token
/// <see cref="WellKnown.EmbedGraph"/> (with media inputs) embeds every row. The vision encoder is compiled at the first image, or at load when the client is prepared (<see cref="PrepareAsync"/>).
/// </summary>
internal sealed class VisualDocumentEmbedderClient : IVisualDocumentEmbedder, ITextReranker
{
    private readonly TaskModel _model;
    private readonly PackedBatchRunner _runner;
    private readonly ITokenizer _tokenizer;
    private readonly IMultimodalArchitecture _multimodal;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly int[] _start, _suffix, _documentSuffix, _imagePrompt;
    private readonly string _prefix;
    private readonly int _imageToken;
    private readonly int _maxLength;
    private VisionEncoder? _vision;

    /// <summary>Compiles the embed graph of <paramref name="model"/> onto its devices.</summary>
    /// <exception cref="NotSupportedException">The model is not a visual late-interaction model.</exception>
    public VisualDocumentEmbedderClient(TaskModel model)
    {
        _model = model;
        var def = model.Definition;
        if (!IsVisual(def))
        {
            throw new NotSupportedException($"Model '{def.Name}' ({def.Architecture}) is not a visual late-interaction (ColPali) model.");
        }

        if (!model.Architectures.TryFindMultimodal(def.Architecture, out var multimodal))
        {
            throw new NotSupportedException($"Architecture '{def.Architecture}' has no image prompt assembly.");
        }

        _multimodal = multimodal;
        _tokenizer = model.CreateTokenizer();
        _start = _tokenizer.Encode(Text(CanonicalKeys.LateInteractionQueryStart), addSpecial: false);
        _prefix = Text(CanonicalKeys.LateInteractionQueryPrefix);
        _suffix = _tokenizer.Encode(Text(CanonicalKeys.LateInteractionQuerySuffix), addSpecial: false);
        _documentSuffix = def.SourceMetadata.ContainsKey(CanonicalKeys.LateInteractionDocumentSuffix)
            ? _tokenizer.Encode(Text(CanonicalKeys.LateInteractionDocumentSuffix), addSpecial: false)
            : _suffix;
        _imagePrompt = _tokenizer.Encode(Text(CanonicalKeys.LateInteractionImagePrompt), addSpecial: false);
        string placeholder = VisionParameters.Of(def)!.ImageToken ?? VisionParameters.DefaultImageToken;
        _imageToken = _tokenizer.TokenId(placeholder) ?? throw new NotSupportedException($"The tokenizer has no token '{placeholder}'.");
        _maxLength = EncoderLoadDefaults.ResolveMaxLength(def, 0, model.Options.MaxBatchTokens);
        _runner = TextEmbedderClient.Compile(model, WellKnown.EmbedGraph, WellKnown.EmbeddingsOutput);
        if (!_runner.PerToken)
        {
            _runner.Dispose();
            throw new NotSupportedException($"Model '{def.Name}': the embed graph pools its output; late interaction needs pooling \"none\".");
        }

        Dimensions = _runner.OutputWidth;
        Metadata = new TaskClientMetadata(ModelKinds.MultiVectorEmbedding, def.Name, def.Architecture);

        string Text(string key) => def.SourceMetadata.TryGetValue(key, out var v) ? v as string ?? "" : "";
    }

    /// <summary>Whether <paramref name="def"/> is a visual late-interaction model this client serves.</summary>
    internal static bool IsVisual(ModelDefinition def)
        => def.SourceMetadata.ContainsKey(CanonicalKeys.LateInteractionImagePrompt) && def.Graphs.ContainsKey(WellKnown.EmbedGraph)
           && def.Graphs.ContainsKey(WellKnown.VisionEncodeGraph);

    /// <summary>Compiles the vision encoder of <paramref name="model"/> (package precompilation compiles it the same way).</summary>
    internal static VisionEncoder CompileVision(TaskModel model)
    {
        model.Architectures.TryFindMultimodal(model.Definition.Architecture, out var multimodal);
        var o = model.Options;
        return VisionEncoder.Create(model.Definition, [.. o.Devices], o.Fallback, null, o.CompileDisabledFeatures(), model.Artifacts.For, multimodal, o.CompileMatrixPrecision(),
            model.CancellationToken, model.BufferPool);
    }

    public TaskClientMetadata Metadata { get; }

    public int Dimensions { get; }

    /// <summary>Longest query (the model's context, at most one batch); queries are not padded to it.</summary>
    public int QueryLength => _maxLength;

    public int DocumentLength => _maxLength;

    public int MaxSequenceLength => _maxLength;

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : serviceKey is null && serviceType.IsInstanceOfType(_tokenizer) ? _tokenizer : null;

    public ITokenizer Tokenizer => _tokenizer;

    /// <inheritdoc/>
    /// <remarks>
    /// Embeds one grey page image and one short query (#1522): the vision encoder is compiled and run at load (otherwise at the first image) and the embed
    /// graph runs once. The page is the model's fixed image size, or 448 x 448 for models that keep the aspect ratio within pixel bounds (the vision
    /// encoder is compiled once for the whole image-size range). A page too large for one batch (a small <see cref="TaskLoadOptions.MaxBatchTokens"/>)
    /// is skipped: requests of that size fail too, the load does not.
    /// </remarks>
    public async Task PrepareAsync(CancellationToken cancellationToken = default)
    {
        int side = VisionParameters.Of(_model.Definition)?.ImageSize is > 0 and var size ? size : 448;
        try
        {
            using var page = await EmbedImagesAsync([VisionWarmUp.Image(side, side)], cancellationToken).ConfigureAwait(false);
        }
        catch (ArgumentException)
        {
            // The page takes more rows than one batch holds (a small MaxBatchTokens): requests of that size fail too; the load does not.
        }

        using var query = await EmbedAsync(["warm-up"], new MultiVectorEmbeddingOptions { InputType = EmbeddingInputType.Query }, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>The tokens of a text: queries and text documents differ only in what follows them (the model's suffixes).</summary>
    internal int[] Tokenize(string text, bool query, MultiVectorEmbeddingOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(text);

        var suffix = query ? _suffix : _documentSuffix;

        // The text's own special-token spellings stay text.
        var body = _tokenizer.Encode(_prefix + text, addSpecial: false, parseSpecial: false);
        int room = _maxLength - _start.Length - suffix.Length;
        if (body.Length > room)
        {
            if (!(options?.Truncate ?? true))
            {
                throw new ArgumentException($"Input has {body.Length + _maxLength - room} tokens; the model accepts at most {_maxLength}.");
            }

            body = body[..Math.Max(0, room)];
        }

        return [.. _start, .. body, .. suffix];
    }

    public Task<MultiVectorEmbeddingResult> EmbedAsync(IReadOnlyList<string> texts, MultiVectorEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(texts);
        cancellationToken.ThrowIfCancellationRequested();
        bool query = options?.InputType == EmbeddingInputType.Query;
        var seqs = texts.Select(t => new PackedSequence(Tokenize(t, query, options))).ToList();
        return BackgroundCompute.RunAsync(_gate, () => Result(seqs), cancellationToken);
    }

    public Task<MultiVectorEmbeddingResult> EmbedImagesAsync(IReadOnlyList<RgbImage> images, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(images);
        foreach (var image in images)
        {
            ArgumentNullException.ThrowIfNull(image, nameof(images));
            image.Validate();
        }

        cancellationToken.ThrowIfCancellationRequested();
        return BackgroundCompute.RunAsync(_gate, () => EmbedImages(images, cancellationToken), cancellationToken);
    }

    private MultiVectorEmbeddingResult EmbedImages(IReadOnlyList<RgbImage> images, CancellationToken cancellationToken)
    {
        _vision ??= CompileVision(_model);
        var embeddings = new List<MultiVectorEmbedding>(images.Count);
        var counts = new List<int>(images.Count);
        var batch = new List<PackedSequence>();
        int rows = 0;
        try
        {
            foreach (var image in images)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var preprocessed = _vision.Preprocess(image);
                var context = new MultimodalContext(_model.Definition, LookupToken) { EncodeText = text => _tokenizer.Encode(text, addSpecial: false, parseSpecial: false) };
                var prompt = _multimodal.Assemble(context, _imagePrompt, [preprocessed], 0);
                if (prompt.Length > _runner.MaxBatchTokens)
                {
                    throw new ArgumentException($"The image takes {prompt.Length} rows; at most {_runner.MaxBatchTokens} fit one batch (MaxBatchTokens).", nameof(images));
                }

                // One pass per batch of whole images, so only one batch's image rows are held at a time.
                if (rows + prompt.Length > _runner.MaxBatchTokens)
                {
                    Flush();
                }

                var tokens = new int[prompt.Length];
                for (int r = 0; r < tokens.Length; r++)
                {
                    tokens[r] = prompt.ImageIndex[r] >= 0 ? _imageToken : prompt.Tokens[r];
                }

                batch.Add(new PackedSequence(tokens, Positions: prompt.Positions, Media: new PackedMedia(_vision.EncodeToArray(preprocessed), prompt.ImageRow)));
                rows += tokens.Length;
            }

            Flush();
        }
        catch
        {
            foreach (var embedding in embeddings)
            {
                embedding.Dispose();
            }

            throw;
        }

        return new MultiVectorEmbeddingResult(embeddings, counts);

        void Flush()
        {
            var result = Result(batch);
            embeddings.AddRange(result.Embeddings);
            counts.AddRange(result.TokenCounts);
            batch.Clear();
            rows = 0;
        }
    }

    // A layout's tokens may be plain vocabulary entries under another spelling (the byte-level newlines of the tile layout).
    private int? LookupToken(string text)
        => _tokenizer.TokenId(text) ?? (_tokenizer.Encode(text, addSpecial: false) is [var id] ? id : null);

    // Runs seqs into one pooled block (each pass reads its rows straight into it) and hands out one pooled owner per embedding.
    private MultiVectorEmbeddingResult Result(IReadOnlyList<PackedSequence> seqs)
    {
        var pool = _model.BufferPool;
        var embeddings = new List<MultiVectorEmbedding>(seqs.Count);
        try
        {
            using var block = _runner.Run(seqs, pool);
            int offset = 0;
            foreach (var seq in seqs)
            {
                int n = _runner.OutputLength(seq);
                embeddings.Add(new MultiVectorEmbedding(pool.RentCopy<float>(block.Span.Slice(offset, n)), Dimensions, seq.Tokens));
                offset += n;
            }
        }
        catch
        {
            foreach (var embedding in embeddings)
            {
                embedding.Dispose();
            }

            throw;
        }

        return new MultiVectorEmbeddingResult(embeddings, [.. seqs.Select(s => s.Tokens.Length)]);
    }

    /// <summary>
    /// MaxSim reranking of text documents: <see cref="TextRerankingResult.Logits"/> are the MaxSim scores, <see cref="TextRerankingResult.Scores"/> the same
    /// divided by the query's vector count.
    /// </summary>
    public Task<TextRerankingResult> RerankAsync(string query, IReadOnlyList<string> documents, TextRerankingOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(query);
        ArgumentNullException.ThrowIfNull(documents);
        cancellationToken.ThrowIfCancellationRequested();
        var o = new MultiVectorEmbeddingOptions { Truncate = options?.Truncate ?? true };
        List<PackedSequence> seqs = [new(Tokenize(query, query: true, o)), .. documents.Select(d => new PackedSequence(Tokenize(d, query: false, o)))];
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            using var all = Result(seqs);
            var q = all.Embeddings[0];
            var logits = all.Embeddings.Skip(1).Select(d => LateInteraction.MaxSim(q, d)).ToArray();
            return new TextRerankingResult([.. logits.Select(l => l / Math.Max(1, q.Count))], logits, [.. all.TokenCounts.Skip(1).Select(c => c + all.TokenCounts[0])]);
        }, cancellationToken);
    }

    public void Dispose()
    {
        _runner.Dispose();
        _vision?.Dispose();
        _gate.Dispose();
    }
}
