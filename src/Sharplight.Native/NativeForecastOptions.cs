using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_forecast_options</c> (#1490).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeForecastOptions
{
    public uint StructSize;
    public uint Flags;
    public nint Cancellation;
    public float* QuantileLevels;
    public nuint QuantileLevelCount;
    public NativeCovariate* Covariates;
    public nuint CovariateCount;
    public ulong Seed;
    public int Horizon;
    public int Samples;
    public float Temperature;
    public int TopK;
    public int PatchSize;
    public uint Reserved;
}
