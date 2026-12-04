using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_segmentation_result</c> (#1487).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeSegmentationResult
{
    public uint StructSize;
    public uint MaskSize;
    public nuint MaskCount;
    public double TotalMs;
    public float ObjectScore;
    public uint Reserved;
    public NativeSegmentMask* Masks;
}
