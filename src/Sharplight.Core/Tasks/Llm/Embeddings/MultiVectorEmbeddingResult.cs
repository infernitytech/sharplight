namespace Sharplight.Llm.Embeddings;

/// <summary>Multi-vector embeddings of a batch, in input order, plus the token counts the model processed.</summary>
public sealed record MultiVectorEmbeddingResult(IReadOnlyList<MultiVectorEmbedding> Embeddings, IReadOnlyList<int> TokenCounts)
{
    /// <summary>Sum of <see cref="TokenCounts"/>.</summary>
    public int TotalTokens => TokenCounts.Sum();
}
