using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary>
/// Lays out a result of several parts (the header struct, arrays, strings) in one native allocation, released with one <c>sharplight_free</c>
/// (#1485): reserve every part first, then <see cref="Allocate"/> and fill them through <see cref="At{T}(int)"/> / <see cref="Put(int, string?)"/>.
/// The large arrays (<see cref="ReserveOutput{T}(int)"/>) go into memory of the host's output allocator when the call has one (#1518).
/// </summary>
/// <param name="output">The call's output allocator; <see cref="NativeOutput.None"/> keeps everything in the block.</param>
internal sealed unsafe class NativeBlock(NativeOutput output)
{
    private readonly List<(nuint Size, nuint Alignment)> _outputs = [];
    private byte*[] _outputMemory = [];
    private int _size;
    private byte* _block;

    /// <summary>A block without an output allocator.</summary>
    public NativeBlock()
        : this(NativeOutput.None)
    {
    }

    /// <summary>Reserves <paramref name="count"/> values of <typeparamref name="T"/>, aligned for it; returns their offset (-1 for none).</summary>
    public int Reserve<T>(int count)
        where T : unmanaged
    {
        if (count == 0)
        {
            return -1;
        }

        int alignment = sizeof(T) >= 8 ? 8 : sizeof(T) >= 4 ? 4 : 1;
        _size = (_size + alignment - 1) & ~(alignment - 1);
        int offset = _size;
        _size = checked(_size + count * sizeof(T));
        return offset;
    }

    /// <summary>
    /// Reserves a large array of <paramref name="count"/> values: in the block, or in memory of the host's output allocator (asked for in
    /// <see cref="Allocate"/>, not zeroed: the writer fills all of it). Returns a handle for <see cref="At{T}(int)"/> (-1 for none).
    /// </summary>
    public int ReserveOutput<T>(int count)
        where T : unmanaged
    {
        if (count == 0 || !output.IsSet)
        {
            return Reserve<T>(count);
        }

        _outputs.Add((checked((nuint)count * (nuint)sizeof(T)), sizeof(T) >= 8 ? 8u : sizeof(T) >= 4 ? 4u : 1u));
        return -2 - (_outputs.Count - 1);
    }

    /// <summary>Reserves room for <paramref name="text"/> with its terminator; -1 for null.</summary>
    public int Reserve(string? text)
    {
        if (text is null)
        {
            return -1;
        }

        int offset = _size;
        _size = checked(_size + Utf8.SizeOf(text));
        return offset;
    }

    /// <summary>Allocates the reserved parts, zeroed; the first reserved part (the header) is at the start.</summary>
    public byte* Allocate()
    {
        // The host's buffers first: a refusal (OUT_OF_MEMORY) then leaves nothing of ours to free. What the host handed out stays its own.
        _outputMemory = new byte*[_outputs.Count];
        for (int i = 0; i < _outputs.Count; i++)
        {
            _outputMemory[i] = output.Allocate(_outputs[i].Size, _outputs[i].Alignment);
        }

        _block = (byte*)NativeMemory.AllocZeroed((nuint)Math.Max(_size, 1));
        return _block;
    }

    /// <summary>
    /// Releases the block after a failure between <see cref="Allocate"/> and handing the result out (#1531: the engine writes into a reserved
    /// part). What the host's allocator handed out stays the host's (docs/c-api.md, "Output buffers").
    /// </summary>
    public void Free()
    {
        NativeMemory.Free(_block);
        _block = null;
    }

    /// <summary>The part reserved at <paramref name="offset"/> (or the host's buffer of a <see cref="ReserveOutput{T}(int)"/> handle); null for -1.</summary>
    public T* At<T>(int offset)
        where T : unmanaged
        => offset >= 0 ? (T*)(_block + offset) : offset == -1 ? null : (T*)_outputMemory[-2 - offset];

    /// <summary>Writes <paramref name="text"/> into the room reserved at <paramref name="offset"/>; null for null.</summary>
    public byte* Put(int offset, string? text)
    {
        if (offset < 0 || text is null)
        {
            return null;
        }

        Utf8.Write(text, _block + offset);
        return _block + offset;
    }
}
