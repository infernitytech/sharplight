using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_embedding_result</c> (#1485).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeEmbeddingResult
{
    public uint StructSize;
    public uint Dimensions;
    public nuint Count;
    public ulong TotalTokens;
    public double TotalMs;
    public float* Embeddings;
    public int* TokenCounts;
}
