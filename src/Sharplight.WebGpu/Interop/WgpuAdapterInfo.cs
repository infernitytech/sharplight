using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUAdapterInfo</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuAdapterInfo
{
    public WgpuChainedStruct* NextInChain;
    public WgpuStringView Vendor;
    public WgpuStringView Architecture;
    public WgpuStringView Device;
    public WgpuStringView Description;
    public WgpuBackendType BackendType;
    public WgpuAdapterType AdapterType;
    public uint VendorID;
    public uint DeviceID;
    public uint SubgroupMinSize;
    public uint SubgroupMaxSize;
}
