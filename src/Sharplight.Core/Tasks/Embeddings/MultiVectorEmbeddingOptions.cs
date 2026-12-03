namespace Sharplight.Embeddings;

/// <summary>Per-request options of <see cref="IMultiVectorEmbedder.EmbedAsync"/>.</summary>
public sealed record MultiVectorEmbeddingOptions
{
    /// <summary>
    /// Embed the texts as queries or documents (null = documents). Queries get the query marker (and are padded with [MASK] to
    /// <see cref="IMultiVectorEmbedder.QueryLength"/> when the model expands queries), documents the document marker, and document vectors of
    /// punctuation are dropped.
    /// </summary>
    public EmbeddingInputType? InputType { get; init; }

    /// <summary>Cut inputs longer than <see cref="IMultiVectorEmbedder.QueryLength"/> / <see cref="IMultiVectorEmbedder.DocumentLength"/> (default); false = reject them.</summary>
    public bool Truncate { get; init; } = true;
}
