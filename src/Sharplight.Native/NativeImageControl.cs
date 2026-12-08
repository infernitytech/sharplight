using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_image_control</c> (#1488).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeImageControl
{
    public uint StructSize;
    public int Mode;
    public float Scale;
    public float Start;
    public float End;
    public uint Encoding;
    public NativeImage* Image;
}
