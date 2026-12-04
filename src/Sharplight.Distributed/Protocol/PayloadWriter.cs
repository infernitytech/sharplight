using System.Buffers.Binary;
using System.Text;

namespace Sharplight.Distributed.Protocol;

/// <summary>
/// Builds a frame payload: little-endian integers, length-prefixed UTF-8 strings and byte blocks. The bytes live in arrays rented from a
/// <see cref="BufferPool"/> (#1516, docs/api/buffers.md): dispose the writer (<c>using var w = new PayloadWriter(…)</c>) to return them, or keep
/// it and <see cref="Clear"/> it for the next message (the execution and reply writers of a segment).
/// </summary>
internal sealed class PayloadWriter : IDisposable
{
    private readonly PooledBufferWriter<byte> _buffer;

    /// <param name="initialCapacity">Bytes to rent up front (0: at the first write).</param>
    /// <param name="pool">The pool, or null for <see cref="BufferPool.Shared"/> (usually the connection's <c>ISegmentConnection.Pool</c>).</param>
    public PayloadWriter(int initialCapacity = 0, BufferPool? pool = null) => _buffer = new PooledBufferWriter<byte>(pool, initialCapacity);

    /// <summary>Whether the writer is kept and reused for the next message (a lane's reply writer): code that sends it does not dispose it.</summary>
    public bool Reused { get; init; }

    /// <summary>The bytes written so far, valid until the next write, <see cref="Clear"/> or <see cref="Dispose"/>.</summary>
    public ReadOnlySpan<byte> WrittenSpan => _buffer.WrittenSpan;

    /// <summary>Bytes written so far.</summary>
    public int Length => _buffer.WrittenCount;

    /// <summary>Overwrites the double written at <paramref name="position"/> (a value known only after the bytes behind it were written).</summary>
    public void SetDouble(int position, double value)
        => BinaryPrimitives.WriteDoubleLittleEndian(System.Runtime.InteropServices.MemoryMarshal.AsMemory(_buffer.WrittenMemory).Span[position..], value);

    /// <summary>Forgets what was written, keeping the buffer.</summary>
    public void Clear() => _buffer.Clear();

    /// <summary>Returns the buffer to its pool. Idempotent.</summary>
    public void Dispose() => _buffer.Dispose();

    public PayloadWriter Byte(byte value)
    {
        _buffer.GetSpan(1)[0] = value;
        _buffer.Advance(1);
        return this;
    }

    public PayloadWriter Bool(bool value) => Byte(value ? (byte)1 : (byte)0);

    public PayloadWriter Int32(int value)
    {
        BinaryPrimitives.WriteInt32LittleEndian(_buffer.GetSpan(4), value);
        _buffer.Advance(4);
        return this;
    }

    public PayloadWriter UInt32(uint value)
    {
        BinaryPrimitives.WriteUInt32LittleEndian(_buffer.GetSpan(4), value);
        _buffer.Advance(4);
        return this;
    }

    public PayloadWriter Int64(long value)
    {
        BinaryPrimitives.WriteInt64LittleEndian(_buffer.GetSpan(8), value);
        _buffer.Advance(8);
        return this;
    }

    public PayloadWriter Double(double value)
    {
        BinaryPrimitives.WriteDoubleLittleEndian(_buffer.GetSpan(8), value);
        _buffer.Advance(8);
        return this;
    }

    public PayloadWriter String(string value)
    {
        int length = Encoding.UTF8.GetByteCount(value);
        Int32(length);
        Encoding.UTF8.GetBytes(value, _buffer.GetSpan(length));
        _buffer.Advance(length);
        return this;
    }

    /// <summary>A length-prefixed byte block.</summary>
    public PayloadWriter Bytes(ReadOnlySpan<byte> value)
    {
        Int32(value.Length);
        return Raw(value);
    }

    /// <summary>Bytes without a length prefix.</summary>
    public PayloadWriter Raw(ReadOnlySpan<byte> value)
    {
        value.CopyTo(_buffer.GetSpan(value.Length));
        _buffer.Advance(value.Length);
        return this;
    }

    /// <summary>A name-to-value map (symbols, scalars), enumerated without boxing an enumerator (the execution path).</summary>
    public PayloadWriter Map(Dictionary<string, long> values)
    {
        Int32(values.Count);
        foreach (var (key, value) in values)
        {
            String(key);
            Int64(value);
        }

        return this;
    }

    /// <summary>A name-to-value map (symbols, scalars).</summary>
    public PayloadWriter Map(IReadOnlyDictionary<string, long> values)
    {
        Int32(values.Count);
        foreach (var (key, value) in values)
        {
            String(key);
            Int64(value);
        }

        return this;
    }

    /// <summary>The indices of the set flags (a count, then the indices).</summary>
    public PayloadWriter Indices(IReadOnlyList<bool> flags)
    {
        Int32(flags.Count(f => f));
        for (int i = 0; i < flags.Count; i++)
        {
            if (flags[i])
            {
                Int32(i);
            }
        }

        return this;
    }

    /// <summary>A length-prefixed byte block of <paramref name="length"/> bytes the caller fills in the returned span (before the next write).</summary>
    public Span<byte> Block(int length)
    {
        Int32(length);
        var span = _buffer.GetSpan(length)[..length];
        _buffer.Advance(length);
        return span;
    }

    public PayloadWriter Strings(IReadOnlyCollection<string> values)
    {
        Int32(values.Count);
        foreach (var value in values)
        {
            String(value);
        }

        return this;
    }
}
