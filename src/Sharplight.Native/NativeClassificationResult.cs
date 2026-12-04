using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_classification_result</c> (#1485).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeClassificationResult
{
    public uint StructSize;
    public uint TextSize;
    public nuint TextCount;
    public double TotalMs;
    public NativeTextClassification* Texts;
}
