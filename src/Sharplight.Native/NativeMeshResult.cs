using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_mesh_result</c> (#1488).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeMeshResult
{
    public uint StructSize;
    public uint Flags;
    public nuint VertexCount;
    public nuint TriangleCount;
    public ulong Seed;
    public double TotalMs;
    public float* Positions;
    public float* Normals;
    public byte* Colors;
    public int* Indices;
    public byte* Glb;
    public nuint GlbSize;
}
