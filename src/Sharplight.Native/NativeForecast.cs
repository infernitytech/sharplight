using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_forecast</c> (#1490).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeForecast
{
    public uint StructSize;
    public uint Horizon;
    public nuint QuantileCount;
    public float* QuantileLevels;
    public float* Quantiles;
    public float* Mean;
}
