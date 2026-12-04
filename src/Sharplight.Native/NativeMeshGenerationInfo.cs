using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_mesh_generation_info</c> (#1488).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeMeshGenerationInfo
{
    public uint StructSize;
    public uint Flags;
    public int MaxImages;
    public int Steps;
    public float GuidanceScale;
    public int Resolution;
}
