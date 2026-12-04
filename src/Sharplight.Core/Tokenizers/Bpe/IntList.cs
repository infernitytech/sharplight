using System.Buffers;

namespace Sharplight.Tokenizers.Bpe;

/// <summary>
/// Minimal growable int buffer passed by reference through the encoder (avoids <see cref="List{T}"/> overhead on the hot path). Its array is
/// rented from <see cref="ArrayPool{T}.Shared"/>; <see cref="Dispose"/> returns it (#1512). Never copy the struct: pass it by <c>ref</c>.
/// </summary>
internal struct IntList : IDisposable
{
    private int[] _buffer;
    private int _count;

    public IntList(int capacity)
    {
        _buffer = ArrayPool<int>.Shared.Rent(Math.Max(capacity, 1));
        _count = 0;
    }

    public readonly int Count => _count;

    public void Add(int value)
    {
        if (_count == _buffer.Length)
        {
            Grow(_count + 1);
        }

        _buffer[_count++] = value;
    }

    public void AddRange(ReadOnlySpan<int> values)
    {
        if (_count + values.Length > _buffer.Length)
        {
            Grow(_count + values.Length);
        }

        values.CopyTo(_buffer.AsSpan(_count));
        _count += values.Length;
    }

    public readonly ReadOnlySpan<int> AsSpan() => _buffer.AsSpan(0, _count);

    public readonly int[] ToArray() => _buffer.AsSpan(0, _count).ToArray();

    public void Dispose()
    {
        if (_buffer is { Length: > 0 } buffer)
        {
            _buffer = [];
            _count = 0;
            ArrayPool<int>.Shared.Return(buffer);
        }
    }

    private void Grow(int needed)
    {
        var larger = ArrayPool<int>.Shared.Rent(Math.Max(_buffer.Length * 2, needed));
        _buffer.AsSpan(0, _count).CopyTo(larger);
        if (_buffer.Length > 0)
        {
            ArrayPool<int>.Shared.Return(_buffer);
        }

        _buffer = larger;
    }
}
