namespace Sharplight.Embeddings;

/// <summary>Per-request options of <see cref="ISparseEmbedder.EmbedAsync"/>.</summary>
public sealed record SparseEmbeddingOptions
{
    /// <summary>
    /// Embed the texts as queries or documents (null = documents). Asymmetric models encode the two differently: the "query" / "document"
    /// prompts, and the inference-free query side of OpenSearch's doc-only models (tokens weighted by a table, no model pass).
    /// </summary>
    public EmbeddingInputType? InputType { get; init; }

    /// <summary>Cut inputs longer than <see cref="ISparseEmbedder.MaxSequenceLength"/> (default); false = reject them.</summary>
    public bool Truncate { get; init; } = true;

    /// <summary>Keep only the this many largest weights per vector (index pruning); null = every non-zero weight.</summary>
    public int? MaxEntries { get; init; }
}
