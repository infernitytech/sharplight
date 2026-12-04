using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_depth_result</c> (#1487).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeDepthResult
{
    public uint StructSize;
    public int Width;
    public int Height;
    public float Min;
    public float Max;
    public uint Reserved;
    public double TotalMs;
    public float* Values;
}
