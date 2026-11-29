namespace Sharplight.Llm.Embeddings;

/// <summary>Per-request options of <see cref="ISparseEmbedder.EmbedAsync"/>.</summary>
public sealed record SparseEmbeddingOptions
{
    /// <summary>Cut inputs longer than <see cref="ISparseEmbedder.MaxSequenceLength"/> (default); false = reject them.</summary>
    public bool Truncate { get; init; } = true;
    /// <summary>Keep only the this many largest weights per vector (index pruning); null = every non-zero weight.</summary>
    public int? MaxEntries { get; init; }
}
