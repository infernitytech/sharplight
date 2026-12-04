using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_upscale_result</c> (#1487).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeUpscaleResult
{
    public uint StructSize;
    public int Scale;
    public double TotalMs;
    public NativeImage Image;
}
