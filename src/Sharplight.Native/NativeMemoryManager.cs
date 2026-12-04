using System.Buffers;

namespace Sharplight.Native;

/// <summary>
/// Native memory (a result's block or the host's output buffer) as <see cref="Memory{T}"/>, so the engine writes into it directly (#1531:
/// <c>ITextEmbedder.EmbedIntoAsync</c>). It owns nothing: the memory must outlive every use of <see cref="MemoryManager{T}.Memory"/>.
/// </summary>
/// <param name="pointer">The first value.</param>
/// <param name="length">The number of values.</param>
internal sealed unsafe class NativeMemoryManager<T>(T* pointer, int length) : MemoryManager<T>
    where T : unmanaged
{
    public override Span<T> GetSpan() => new(pointer, length);

    public override MemoryHandle Pin(int elementIndex = 0)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThan((uint)elementIndex, (uint)length, nameof(elementIndex));
        return new MemoryHandle(pointer + elementIndex);
    }

    public override void Unpin()
    {
    }

    protected override void Dispose(bool disposing)
    {
    }
}
