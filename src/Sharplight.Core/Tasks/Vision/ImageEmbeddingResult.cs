namespace Sharplight.Vision;

/// <summary>
/// The result of <see cref="IImageEmbedder.EmbedImageAsync"/> and <see cref="IImageEmbedder.EmbedTextAsync"/>. Results the engine produces own a
/// pooled vector (docs/api/buffers.md, #1514): dispose them; <see cref="Embedding"/> is valid until then.
/// </summary>
/// <param name="Embedding">The embedding vector, <see cref="IImageEmbedder.Dimensions"/> entries (L2-normalized unless the request turned that off).</param>
public sealed record ImageEmbeddingResult(ReadOnlyMemory<float> Embedding) : IDisposable
{
    private readonly ReadOnlyMemory<float> _embedding = Embedding;
    private readonly ResultBuffers? _buffers;

    /// <summary>Creates a result that owns a pooled vector: <see cref="Dispose"/> returns it.</summary>
    /// <param name="embedding">The vector; the result takes it over.</param>
    public ImageEmbeddingResult(PooledBuffer<float> embedding)
        : this((embedding ?? throw new ArgumentNullException(nameof(embedding))).Memory)
    {
        _buffers = ResultBuffers.Of(embedding);
    }

    /// <summary>The embedding vector (borrowed: valid until the result is disposed).</summary>
    /// <exception cref="ObjectDisposedException">The result owns a pooled vector and was disposed.</exception>
    public ReadOnlyMemory<float> Embedding
    {
        get
        {
            ResultBuffers.ThrowIfDisposed(_buffers, this);
            return _embedding;
        }

        init => _embedding = value;
    }

    /// <summary>Returns the pooled vector, if the result owns one. Idempotent.</summary>
    public void Dispose() => _buffers?.Dispose();
}
