using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_text_recognition_result</c> (#1487).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeTextRecognitionResult
{
    public uint StructSize;
    public uint RegionSize;
    public nuint RegionCount;
    public double TotalMs;
    public byte* Text;
    public NativeTextRegion* Regions;
}
