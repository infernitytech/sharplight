using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_rerank_result</c> (#1485).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeRerankResult
{
    public uint StructSize;
    public uint Reserved;
    public nuint Count;
    public ulong TotalTokens;
    public double TotalMs;
    public float* Scores;
    public float* Logits;
    public int* TokenCounts;
}
