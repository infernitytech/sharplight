using System.Runtime.InteropServices;
using Sharplight.Models;

namespace Sharplight.Tests;

/// <summary>
/// Weight bytes in managed memory, with an address for the zero-copy path. The bytes lie on the pinned object heap, not behind a pinning
/// <see cref="GCHandle"/>: a handle nobody frees keeps every weight of every test in memory until the process ends (#430), these go away
/// with the last compiled model or graph that names the source.
/// </summary>
internal sealed class MemSource : IWeightSource
{
    private readonly byte[] _data;
    private readonly bool _zeroCopy;

    /// <summary>Copies <paramref name="data"/>; <paramref name="zeroCopy"/> false hides the address, so that consumers read the bytes.</summary>
    public MemSource(byte[] data, bool zeroCopy = true)
    {
        _data = GC.AllocateUninitializedArray<byte>(data.Length, pinned: true);
        data.CopyTo(_data, 0);
        _zeroCopy = zeroCopy;
    }

    public long ByteLength => _data.Length;
    public void Read(long offset, Span<byte> destination) => _data.AsSpan((int)offset, destination.Length).CopyTo(destination);
    public nint TryGetPointer() => _zeroCopy ? Marshal.UnsafeAddrOfPinnedArrayElement(_data, 0) : 0;
}
