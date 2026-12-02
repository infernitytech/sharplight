using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_progress</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeProgress
{
    public uint StructSize;
    public int Phase;
    public ulong Completed;
    public ulong Total;
    public ulong Cached;
    public byte* Device;
}
