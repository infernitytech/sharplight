namespace Sharplight.Bio;

/// <summary>
/// The embeddings of a batch of sequences, in input order. The embeddings own pooled buffers (docs/api/buffers.md); <see cref="Dispose"/> disposes
/// every one of them, so write <c>using var result = await model.EmbedAsync(…)</c> and copy what you keep.
/// </summary>
/// <param name="Embeddings">One embedding per sequence; disposed with the result.</param>
public sealed record BioSequenceEmbeddingResult(IReadOnlyList<BioSequenceEmbedding> Embeddings) : IDisposable
{
    /// <summary>Disposes every embedding (returns their buffers to the pool). Idempotent.</summary>
    public void Dispose()
    {
        foreach (var embedding in Embeddings)
        {
            embedding.Dispose();
        }
    }
}
