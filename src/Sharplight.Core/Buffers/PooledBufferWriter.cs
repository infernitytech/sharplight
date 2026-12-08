using System.Buffers;

namespace Sharplight;

/// <summary>
/// An <see cref="IBufferWriter{T}"/> over arrays rented from a <see cref="BufferPool"/>: the destination for the streaming overloads
/// (<c>Encode(audio, IBufferWriter&lt;byte&gt;)</c>, ...) when the caller has no buffer of its own. <see cref="DetachBuffer"/> hands the written
/// elements over as a <see cref="PooledBuffer{T}"/> without copying; <see cref="Dispose"/> returns the array otherwise. Not thread-safe.
/// </summary>
/// <typeparam name="T">The element type.</typeparam>
public sealed class PooledBufferWriter<T> : IBufferWriter<T>, IDisposable
{
    private const int MinimumCapacity = 256;
    private readonly BufferPool _pool;
    private T[] _array = [];
    private int _written;
    private bool _disposed;

    /// <summary>Creates a writer.</summary>
    /// <param name="pool">The pool to rent from, or <see langword="null"/> for <see cref="BufferPool.Shared"/>.</param>
    /// <param name="initialCapacity">Elements to rent up front (0 rents at the first write).</param>
    public PooledBufferWriter(BufferPool? pool = null, int initialCapacity = 0)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(initialCapacity);
        _pool = pool ?? BufferPool.Shared;
        if (initialCapacity > 0)
        {
            _array = _pool.RentArray<T>(initialCapacity);
        }
    }

    /// <summary>The number of elements written.</summary>
    public int WrittenCount => _written;

    /// <summary>The written elements, valid until the next write, <see cref="DetachBuffer"/>, <see cref="Clear"/> or <see cref="Dispose"/>.</summary>
    public ReadOnlySpan<T> WrittenSpan => _array.AsSpan(0, _written);

    /// <summary>The written elements, valid until the next write, <see cref="DetachBuffer"/>, <see cref="Clear"/> or <see cref="Dispose"/>.</summary>
    public ReadOnlyMemory<T> WrittenMemory => _array.AsMemory(0, _written);

    /// <inheritdoc />
    public void Advance(int count)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(count);
        if (count > _array.Length - _written)
        {
            throw new InvalidOperationException($"Advancing {count} elements past the {_array.Length - _written} requested.");
        }

        _written += count;
    }

    /// <inheritdoc />
    public Memory<T> GetMemory(int sizeHint = 0)
    {
        Ensure(sizeHint);
        return _array.AsMemory(_written);
    }

    /// <inheritdoc />
    public Span<T> GetSpan(int sizeHint = 0)
    {
        Ensure(sizeHint);
        return _array.AsSpan(_written);
    }

    /// <summary>Hands the written elements over as an owner (no copy) and leaves the writer empty, ready for new writes.</summary>
    /// <returns>The written elements; the caller disposes it.</returns>
    public PooledBuffer<T> DetachBuffer()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var buffer = _array.Length == 0 ? new PooledBuffer<T>([], 0, null) : new PooledBuffer<T>(_array, _written, _pool);
        _array = [];
        _written = 0;
        return buffer;
    }

    /// <summary>Forgets the written elements and keeps the array for new writes.</summary>
    public void Clear() => _written = 0;

    /// <summary>Returns the array to the pool (unless detached). Idempotent.</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        if (_array.Length > 0)
        {
            _pool.ReturnArray(_array);
        }

        _array = [];
        _written = 0;
    }

    private void Ensure(int sizeHint)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentOutOfRangeException.ThrowIfNegative(sizeHint);
        int needed = Math.Max(sizeHint, 1);
        if (_array.Length - _written >= needed)
        {
            return;
        }

        int capacity = (int)Math.Min(Array.MaxLength, Math.Max(Math.Max(MinimumCapacity, (long)_written + needed), 2L * _array.Length));
        if (capacity - _written < needed)
        {
            throw new OutOfMemoryException($"A {typeof(T).Name} buffer of {(long)_written + needed} elements exceeds the largest array.");
        }

        var larger = _pool.RentArray<T>(capacity);
        _array.AsSpan(0, _written).CopyTo(larger);
        if (_array.Length > 0)
        {
            _pool.ReturnArray(_array);
        }

        _array = larger;
    }
}
