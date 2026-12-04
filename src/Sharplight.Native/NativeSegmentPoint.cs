using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_segment_point</c> (#1487).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeSegmentPoint
{
    public float X;
    public float Y;
    public int Positive;
    public uint Reserved;
}
