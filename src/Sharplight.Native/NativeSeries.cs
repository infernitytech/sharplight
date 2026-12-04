using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_series</c> (#1490).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeSeries
{
    public float* Values;
    public nuint Length;
}
