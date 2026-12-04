using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_image</c> (#1487): an image argument or an image of a result.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeImage
{
    public uint StructSize;
    public int Width;
    public int Height;
    public int Stride;
    public int Format;
    public uint Reserved;
    public byte* Pixels;
}
