using System.Runtime.InteropServices;

namespace Sharplight.Bashkit.Interop;

/// <summary>A borrowed byte view of bashkit's C ABI (<c>BashkitBytes</c>: pointer + length).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct BashkitBytes
{
    public byte* Ptr;
    public nuint Len;

    public BashkitBytes(byte* ptr, int length)
    {
        Ptr = ptr;
        Len = (nuint)length;
    }

    public readonly ReadOnlySpan<byte> AsSpan() => Ptr == null ? [] : new ReadOnlySpan<byte>(Ptr, checked((int)Len));
}
