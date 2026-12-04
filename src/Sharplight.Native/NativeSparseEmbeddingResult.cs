using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_sparse_embedding_result</c> (#1490).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeSparseEmbeddingResult
{
    public uint StructSize;
    public uint VocabularySize;
    public nuint Count;
    public ulong TotalTokens;
    public double TotalMs;
    public nuint* Offsets;
    public int* Indices;
    public float* Weights;
    public int* TokenCounts;
}
