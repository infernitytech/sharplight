using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_semantic_result</c> (#1487).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeSemanticResult
{
    public uint StructSize;
    public int Width;
    public int Height;
    public int ClassCount;
    public double TotalMs;
    public int* Classes;
    public byte** ClassNames;
    public float* Logits;
    public int LogitsWidth;
    public int LogitsHeight;
    public float* Alpha;
}
