namespace Sharplight.Audio;

/// <summary>
/// The result of <see cref="IAudioEmbedder.EmbedAudioAsync"/> and <see cref="IAudioEmbedder.EmbedTextAsync"/>. An embedder's result owns its
/// pooled vector (docs/api/buffers.md, #1513): dispose it (<c>using var result = …</c>) to return the memory, after which
/// <see cref="Embedding"/> throws. A result built over caller memory owns nothing.
/// </summary>
public sealed class AudioEmbeddingResult : IDisposable
{
    private readonly PooledBuffer<float>? _owner;
    private readonly ReadOnlyMemory<float> _embedding;

    /// <summary>Creates a result over a vector the caller owns (not copied).</summary>
    /// <param name="embedding">The embedding vector.</param>
    public AudioEmbeddingResult(ReadOnlyMemory<float> embedding)
    {
        _embedding = embedding;
    }

    /// <summary>Creates a result that owns a pooled vector: <see cref="Dispose"/> disposes it.</summary>
    /// <param name="embedding">The embedding vector. The result takes ownership.</param>
    public AudioEmbeddingResult(PooledBuffer<float> embedding)
    {
        ArgumentNullException.ThrowIfNull(embedding);
        _owner = embedding;
        _embedding = embedding.Memory;
    }

    /// <summary>
    /// The embedding vector (<see cref="IAudioEmbedder.Dimensions"/> values; unit length unless <see cref="AudioEmbeddingOptions.Normalize"/> was
    /// off). For a pooled result a view valid until <see cref="Dispose"/>.
    /// </summary>
    /// <exception cref="ObjectDisposedException">The result owns a pooled vector and was disposed.</exception>
    public ReadOnlyMemory<float> Embedding
    {
        get
        {
            ObjectDisposedException.ThrowIf(_owner is { IsDisposed: true }, this);
            return _embedding;
        }
    }

    /// <summary>Returns the pooled vector to its pool; a no-op for results over caller memory. Idempotent.</summary>
    public void Dispose() => _owner?.Dispose();
}
