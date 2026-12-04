using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_detection_result</c> (#1487).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeDetectionResult
{
    public uint StructSize;
    public uint ObjectSize;
    public nuint ObjectCount;
    public double TotalMs;
    public NativeDetectedObject* Objects;
}
