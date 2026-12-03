namespace Sharplight.Embeddings;

/// <summary>
/// What a text is embedded as (<see cref="TextEmbeddingOptions.InputType"/>, <see cref="SparseEmbeddingOptions.InputType"/>,
/// <see cref="MultiVectorEmbeddingOptions.InputType"/>). Asymmetric retrieval models encode search queries and the documents they search
/// differently: a "query" / "document" prompt, a query marker and [MASK] expansion (ColBERT), inference-free query weights (OpenSearch's
/// doc-only sparse models). Symmetric models encode both the same way.
/// </summary>
public enum EmbeddingInputType
{
    /// <summary>A document (passage) to be searched.</summary>
    Document,

    /// <summary>A search query.</summary>
    Query,
}
