using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_detected_object</c> (#1487).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeDetectedObject
{
    public uint StructSize;
    public int ClassIndex;
    public float Score;
    public float X;
    public float Y;
    public float Width;
    public float Height;
    public int ReadingOrder;
    public byte* Label;
    public NativeImage Mask;
}
