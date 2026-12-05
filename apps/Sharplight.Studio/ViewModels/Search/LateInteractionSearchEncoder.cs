using Sharplight.Embeddings;
using Sharplight.Vision;

namespace Sharplight.Studio.ViewModels.Search;

/// <summary>
/// A ColBERT (or, for page images, ColPali) model for an index: the token vectors of every passage. A passage longer than the model's document length is encoded in
/// pieces whose vectors are joined (MaxSim takes the best document vector per query vector, so the pieces act as one document), up to
/// <see cref="MaxVectors"/> vectors. A page image keeps all its vectors (about 1,000; ColPali 1,030).
/// </summary>
/// <param name="embedder">The late-interaction model.</param>
internal sealed class LateInteractionSearchEncoder(IMultiVectorEmbedder embedder) : ISearchEncoder
{
    /// <summary>The most token vectors one text passage keeps (at 128 dimensions in 16-bit floats, 256 KB).</summary>
    public const int MaxVectors = 1024;

    /// <inheritdoc/>
    public IndexVectors Vectors => IndexVectors.MultiVector;

    /// <inheritdoc/>
    public int Dimensions => embedder.Dimensions;

    /// <inheritdoc/>
    public async Task<IReadOnlyList<SearchVector>> EncodeDocumentsAsync(IReadOnlyList<string> passages, CancellationToken cancellationToken)
    {
        var pieces = passages.Select(passage => LongTextSplitter.Split(passage, text => DocumentTokens(text), embedder.DocumentLength)).ToList();
        using var result = await embedder.EmbedAsync([.. pieces.SelectMany(piece => piece)], cancellationToken: cancellationToken).ConfigureAwait(false);
        var vectors = new List<SearchVector>(passages.Count);
        int next = 0;
        foreach (var piece in pieces)
        {
            vectors.Add(new SearchVector([], Tokens: Join(result.Embeddings.Skip(next).Take(piece.Count).ToList(), embedder.Dimensions)));
            next += piece.Count;
        }

        return vectors;
    }

    /// <summary>The tokens of a document: the text with the model's special tokens, plus the document marker.</summary>
    private int DocumentTokens(string text) => embedder.Tokenizer.Encode(text).Length + 1;

    /// <inheritdoc/>
    public bool EncodesImages => embedder is IVisualDocumentEmbedder;

    /// <inheritdoc/>
    public async Task<SearchVector> EncodeImageAsync(RgbImage image, CancellationToken cancellationToken)
    {
        if (embedder is not IVisualDocumentEmbedder visual)
        {
            throw new NotSupportedException("The model takes no images.");
        }

        try
        {
            using var result = await visual.EmbedImagesAsync([image], cancellationToken).ConfigureAwait(false);
            return new SearchVector([], Tokens: Keep(result.Embeddings[0]));
        }
        catch (ArgumentException failure)
        {
            throw new InvalidDataException($"The model cannot take this image: {failure.Message}", failure);
        }
    }

    /// <inheritdoc/>
    public async Task<SearchVector> EncodeQueryAsync(string query, CancellationToken cancellationToken)
    {
        using var result = await embedder.EmbedAsync([query], new MultiVectorEmbeddingOptions { InputType = EmbeddingInputType.Query }, cancellationToken).ConfigureAwait(false);
        return new SearchVector([], Tokens: Keep(result.Embeddings[0]));
    }

    /// <summary>A GC copy of <paramref name="embedding"/> for the index, which outlives the engine result (its pooled buffers go back when the result is disposed).</summary>
    /// <param name="embedding">The engine's embedding.</param>
    public static MultiVectorEmbedding Keep(MultiVectorEmbedding embedding)
        => new(embedding.Values.ToArray(), embedding.Dimensions, embedding.TokenIds.Count > 0 ? embedding.TokenIds : null);

    /// <summary>The vectors of several embeddings as one GC copy (the inputs may be disposed afterwards), at most <see cref="MaxVectors"/>.</summary>
    /// <param name="embeddings">The embeddings (at least one).</param>
    /// <param name="dimensions">Floats per vector.</param>
    public static MultiVectorEmbedding Join(IReadOnlyList<MultiVectorEmbedding> embeddings, int dimensions)
    {
        if (embeddings.Count == 1 && embeddings[0].Count <= MaxVectors)
        {
            return Keep(embeddings[0]);
        }

        int rows = Math.Min(MaxVectors, embeddings.Sum(embedding => embedding.Count));
        var values = new float[rows * dimensions];
        int filled = 0;
        foreach (var embedding in embeddings)
        {
            int take = Math.Min(embedding.Count, rows - filled);
            embedding.Values.Span.Slice(0, take * dimensions).CopyTo(values.AsSpan(filled * dimensions));
            filled += take;
        }

        return new MultiVectorEmbedding(values, dimensions);
    }
}
