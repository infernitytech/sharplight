namespace Sharplight.Embeddings;

/// <summary>
/// Multi-vector embeddings of a batch, in input order, plus the token counts the model processed. The engine's embeddings own pooled
/// buffers (docs/api/buffers.md, #1515); <see cref="Dispose"/> disposes every one of them, so write
/// <c>using var result = await embedder.EmbedAsync(…)</c> and copy what you keep.
/// </summary>
/// <param name="Embeddings">One embedding per input; disposed with the result.</param>
/// <param name="TokenCounts">The tokens the model processed per input.</param>
public sealed record MultiVectorEmbeddingResult(IReadOnlyList<MultiVectorEmbedding> Embeddings, IReadOnlyList<int> TokenCounts) : IDisposable
{
    /// <summary>Sum of <see cref="TokenCounts"/>.</summary>
    public int TotalTokens => TokenCounts.Sum();

    /// <summary>Disposes every embedding (returns their buffers to the pool). Idempotent.</summary>
    public void Dispose()
    {
        foreach (var embedding in Embeddings)
        {
            embedding.Dispose();
        }
    }
}
