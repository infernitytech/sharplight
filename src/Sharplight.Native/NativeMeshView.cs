using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_mesh_view</c> (#1488).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeMeshView
{
    public uint StructSize;
    public int Side;
    public NativeImage* Image;
    public NativeImage* Foreground;
}
