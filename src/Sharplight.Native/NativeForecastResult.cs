using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_forecast_result</c> (#1490).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeForecastResult
{
    public uint StructSize;
    public uint ForecastSize;
    public nuint Count;
    public double TotalMs;
    public NativeForecast* Forecasts;
}
