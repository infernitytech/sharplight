using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary>
/// Lays out a result of several parts (the header struct, arrays, strings) in one native allocation, released with one <c>sharplight_free</c>
/// (#1485): reserve every part first, then <see cref="Allocate"/> and fill them through <see cref="At{T}(int)"/> / <see cref="Put(int, string?)"/>.
/// </summary>
internal sealed unsafe class NativeBlock
{
    private int _size;
    private byte* _block;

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
        _block = (byte*)NativeMemory.AllocZeroed((nuint)Math.Max(_size, 1));
        return _block;
    }

    /// <summary>The part reserved at <paramref name="offset"/>; null for -1.</summary>
    public T* At<T>(int offset)
        where T : unmanaged
        => offset < 0 ? null : (T*)(_block + offset);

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
