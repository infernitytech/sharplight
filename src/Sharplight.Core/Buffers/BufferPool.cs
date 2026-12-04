namespace Sharplight;

/// <summary>
/// Where the engine rents the buffers it hands out as <see cref="PooledBuffer{T}"/> results (docs/api/buffers.md, #1505). One pool serves every element type.
/// <see cref="Shared"/> (over <see cref="System.Buffers.ArrayPool{T}.Shared"/>) is used unless a pool is configured: per model through
/// <see cref="Tasks.TaskLoadOptions.BufferPool"/>, for model-less services (audio file encoders, ...) by registering a <see cref="BufferPool"/> in
/// the container. Derive from it for a pool with other storage (pinned arrays for GPU uploads, bounded or instrumented pools). Implementations
/// must be thread-safe.
/// </summary>
public abstract class BufferPool
{
    /// <summary>The default pool: <see cref="ArrayBufferPool"/> over <see cref="System.Buffers.ArrayPool{T}.Shared"/>, arrays not cleared on return.</summary>
    public static BufferPool Shared { get; } = new ArrayBufferPool();

    /// <summary>
    /// Rents a buffer of exactly <paramref name="length"/> elements. Its contents are undefined (a reused array keeps old data): the producer
    /// writes all of it before handing it out. Dispose the result to return the array.
    /// </summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <param name="length">The number of elements (0 gives an empty buffer that holds no array).</param>
    /// <returns>The owner of the buffer.</returns>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="length"/> is negative.</exception>
    public PooledBuffer<T> Rent<T>(int length)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(length);
        return length == 0 ? new PooledBuffer<T>([], 0, null) : new PooledBuffer<T>(RentArray<T>(length), length, this);
    }

    /// <summary>Rents a buffer holding a copy of <paramref name="source"/>.</summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <param name="source">The elements to copy.</param>
    /// <returns>The owner of the copy.</returns>
    public PooledBuffer<T> RentCopy<T>(ReadOnlySpan<T> source)
    {
        var buffer = Rent<T>(source.Length);
        source.CopyTo(buffer.Span);
        return buffer;
    }

    /// <summary>Rents an array of at least <paramref name="minimumLength"/> elements (positive).</summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <param name="minimumLength">The smallest acceptable length.</param>
    /// <returns>The array; it may be longer.</returns>
    protected internal abstract T[] RentArray<T>(int minimumLength);

    /// <summary>Takes back an array <see cref="RentArray{T}(int)"/> handed out. Called once per rented array.</summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <param name="array">The array.</param>
    protected internal abstract void ReturnArray<T>(T[] array);
}
