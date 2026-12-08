using System.Runtime.InteropServices;

namespace Sharplight.Cuda.Interop;

/// <summary><c>CUmemLocation</c>: a location type (<see cref="CudaApi.MemLocationTypeDevice"/>, ...) and its id (the device ordinal).</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct CuMemLocation
{
    public int Type;
    public int Id;
}
