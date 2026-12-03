namespace Sharplight.Embeddings;

/// <summary>Embeddings of a batch, in input order, plus token counts.</summary>
/// <param name="Embeddings">One embedding per input text.</param>
/// <param name="TokenCounts">The tokens the model processed per input text.</param>
public sealed record TextEmbeddingResult(IReadOnlyList<ReadOnlyMemory<float>> Embeddings, IReadOnlyList<int> TokenCounts)
{
    /// <summary>Sum of <see cref="TokenCounts"/>.</summary>
    public int TotalTokens => TokenCounts.Sum();
}
