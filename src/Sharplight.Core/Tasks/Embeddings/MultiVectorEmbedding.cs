namespace Sharplight.Embeddings;

/// <summary>
/// The token vectors of one text: <see cref="Count"/> rows of <see cref="Dimensions"/> floats, row-major in <see cref="Values"/>, with the token id
/// each row belongs to. Embeddings the engine returns own their vectors in a pooled buffer (docs/api/buffers.md, #1515): <see cref="Values"/>
/// and <see cref="Vector(int)"/> are borrowed views, valid until <see cref="Dispose"/> (or the disposal of the
/// <see cref="MultiVectorEmbeddingResult"/> that holds it), which returns the buffer to the model's <see cref="BufferPool"/>.
/// </summary>
public sealed class MultiVectorEmbedding : IDisposable
{
    private readonly PooledBuffer<float>? _owner;
    private readonly ReadOnlyMemory<float> _values;

    /// <summary>Creates an embedding that owns <paramref name="values"/> (row-major, <paramref name="dimensions"/> floats per row) and disposes it with itself.</summary>
    /// <param name="values">The vectors; disposed by <see cref="Dispose"/>.</param>
    /// <param name="dimensions">Floats per vector.</param>
    /// <param name="tokenIds">The token id of each vector, or <see langword="null"/>.</param>
    /// <exception cref="ArgumentException">The lengths do not fit together.</exception>
    public MultiVectorEmbedding(PooledBuffer<float> values, int dimensions, IReadOnlyList<int>? tokenIds = null)
        : this((values ?? throw new ArgumentNullException(nameof(values))).Memory, dimensions, tokenIds)
    {
        _owner = values;
    }

    /// <summary>Creates an embedding over <paramref name="values"/> the caller keeps (row-major, <paramref name="dimensions"/> floats per row; <see cref="Dispose"/> does nothing).</summary>
    /// <param name="values">The vectors. Not copied.</param>
    /// <param name="dimensions">Floats per vector.</param>
    /// <param name="tokenIds">The token id of each vector, or <see langword="null"/>.</param>
    /// <exception cref="ArgumentException">The lengths do not fit together.</exception>
    public MultiVectorEmbedding(ReadOnlyMemory<float> values, int dimensions, IReadOnlyList<int>? tokenIds = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dimensions);
        if (values.Length % dimensions != 0)
        {
            throw new ArgumentException($"{values.Length} values are not a whole number of {dimensions}-float vectors.", nameof(values));
        }

        if (tokenIds is not null && tokenIds.Count != values.Length / dimensions)
        {
            throw new ArgumentException($"{tokenIds.Count} token ids for {values.Length / dimensions} vectors.", nameof(tokenIds));
        }

        _values = values;
        Count = values.Length / dimensions;
        Dimensions = dimensions;
        TokenIds = tokenIds ?? [];
    }

    /// <summary>All vectors, row-major: a borrowed view, valid until <see cref="Dispose"/> (throws <see cref="ObjectDisposedException"/> afterwards).</summary>
    public ReadOnlyMemory<float> Values
    {
        get
        {
            ObjectDisposedException.ThrowIf(_owner?.IsDisposed == true, this);
            return _values;
        }
    }

    /// <summary>Floats per vector.</summary>
    public int Dimensions { get; }

    /// <summary>Number of vectors.</summary>
    public int Count { get; }

    /// <summary>The token id of each vector (empty when unknown).</summary>
    public IReadOnlyList<int> TokenIds { get; }

    /// <summary>Vector <paramref name="index"/>.</summary>
    /// <param name="index">The row.</param>
    /// <returns>The vector's floats: a view of <see cref="Values"/>, valid until <see cref="Dispose"/>.</returns>
    public ReadOnlySpan<float> Vector(int index) => Values.Span.Slice(index * Dimensions, Dimensions);

    /// <summary>Whether <see cref="Dispose"/> ran (always <see langword="false"/> for embeddings over caller memory).</summary>
    public bool IsDisposed => _owner?.IsDisposed ?? false;

    /// <summary>Returns the vectors' buffer to its pool. Idempotent.</summary>
    public void Dispose() => _owner?.Dispose();
}
