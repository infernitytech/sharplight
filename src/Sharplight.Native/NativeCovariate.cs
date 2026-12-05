using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_covariate</c> (#1490).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeCovariate
{
    public byte* Name;
    public float* History;
    public nuint HistoryLength;
    public float* Future;
    public nuint FutureLength;
}
