using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_segment_mask</c> (#1487).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeSegmentMask
{
    public uint StructSize;
    public float Score;
    public ulong Area;
    public NativeImage Mask;
}
