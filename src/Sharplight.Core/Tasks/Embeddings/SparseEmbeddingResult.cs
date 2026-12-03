namespace Sharplight.Embeddings;

/// <summary>Sparse embeddings of a batch, in input order, plus token counts.</summary>
public sealed record SparseEmbeddingResult(IReadOnlyList<SparseVector> Embeddings, IReadOnlyList<int> TokenCounts)
{
    /// <summary>Sum of <see cref="TokenCounts"/>.</summary>
    public int TotalTokens => TokenCounts.Sum();
}
