using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_segment_prompt</c> (#1487).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeSegmentPrompt
{
    public uint StructSize;
    public uint Flags;
    public NativeSegmentPoint* Points;
    public nuint PointCount;
    public float BoxX1;
    public float BoxY1;
    public float BoxX2;
    public float BoxY2;
}
