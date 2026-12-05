using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_text_region</c> (#1487).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeTextRegion
{
    public uint StructSize;
    public uint Flags;
    public float X;
    public float Y;
    public float Width;
    public float Height;
    public float Confidence;
    public uint Reserved;
    public byte* Text;
}
