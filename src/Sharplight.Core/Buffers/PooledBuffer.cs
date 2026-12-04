using System.Buffers;

namespace Sharplight;

/// <summary>
/// A buffer the caller owns (docs/api/buffers.md, #1505): methods that allocate their result return one. <see cref="Length"/> is exact (the
/// rented array behind it may be longer); <see cref="Dispose"/> returns the array to its <see cref="BufferPool"/>, after which
/// <see cref="Memory"/> and <see cref="Span"/> throw and views taken earlier must not be used. Disposing twice is harmless, and a buffer
/// that is never disposed is simply collected (its array is not returned). Not thread-safe while in use; <see cref="Dispose"/> may race
/// with nothing but another <see cref="Dispose"/>.
/// </summary>
/// <typeparam name="T">The element type.</typeparam>
public sealed class PooledBuffer<T> : IMemoryOwner<T>
{
    private readonly BufferPool? _pool;
    private T[]? _array;

    internal PooledBuffer(T[] array, int length, BufferPool? pool)
    {
        _array = array;
        Length = length;
        _pool = pool;
    }

    /// <summary>The number of elements.</summary>
    public int Length { get; }

    /// <summary>Whether <see cref="Dispose"/> ran.</summary>
    public bool IsDisposed => Volatile.Read(ref _array) is null;

    /// <summary>The elements (exactly <see cref="Length"/>), valid until <see cref="Dispose"/>.</summary>
    /// <exception cref="ObjectDisposedException">The buffer was disposed.</exception>
    public Memory<T> Memory => Array().AsMemory(0, Length);

    /// <summary>The elements (exactly <see cref="Length"/>), valid until <see cref="Dispose"/>.</summary>
    /// <exception cref="ObjectDisposedException">The buffer was disposed.</exception>
    public Span<T> Span => Array().AsSpan(0, Length);

    /// <summary>
    /// Wraps an array the caller gives up (no pool: <see cref="Dispose"/> only drops the reference). For producers whose result does not come
    /// from a pool, e.g. a copy made by a library that returns arrays.
    /// </summary>
    /// <param name="array">The array; the buffer covers all of it.</param>
    /// <returns>The owner.</returns>
    public static PooledBuffer<T> FromArray(T[] array)
    {
        ArgumentNullException.ThrowIfNull(array);
        return new PooledBuffer<T>(array, array.Length, null);
    }

    /// <summary>A new array with a copy of the elements, for callers that keep the data beyond the buffer's lifetime.</summary>
    /// <returns>The copy.</returns>
    /// <exception cref="ObjectDisposedException">The buffer was disposed.</exception>
    public T[] ToArray() => Span.ToArray();

    /// <summary>Returns the array to the pool. Idempotent.</summary>
    public void Dispose()
    {
        var array = Interlocked.Exchange(ref _array, null);
        if (array is not null && _pool is not null)
        {
            _pool.ReturnArray(array);
        }
    }

    private T[] Array()
    {
        var array = Volatile.Read(ref _array);
        ObjectDisposedException.ThrowIf(array is null, this);
        return array;
    }
}
