namespace Sharplight.Llm.Embeddings;

/// <summary>Per-request options of <see cref="IMultiVectorEmbedder"/>.</summary>
public sealed record MultiVectorEmbeddingOptions
{
    /// <summary>Cut inputs longer than <see cref="IMultiVectorEmbedder.QueryLength"/> / <see cref="IMultiVectorEmbedder.DocumentLength"/> (default); false = reject them.</summary>
    public bool Truncate { get; init; } = true;
}
