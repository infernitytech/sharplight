using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_image_classification_result</c> (#1487).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeImageClassificationResult
{
    public uint StructSize;
    public uint LabelSize;
    public nuint LabelCount;
    public double TotalMs;
    public NativeLabelScore* Labels;
}
