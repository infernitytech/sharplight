using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_multi_vector_result</c> (#1490).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeMultiVectorResult
{
    public uint StructSize;
    public uint Dimensions;
    public nuint Count;
    public ulong TotalTokens;
    public double TotalMs;
    public nuint* Offsets;
    public float* Vectors;
    public int* TokenIds;
    public int* TokenCounts;
}
