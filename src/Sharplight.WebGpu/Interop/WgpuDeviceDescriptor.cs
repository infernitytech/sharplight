using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUDeviceDescriptor</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuDeviceDescriptor
{
    public WgpuChainedStruct* NextInChain;
    public WgpuStringView Label;
    public nuint RequiredFeatureCount;
    public WgpuFeatureName* RequiredFeatures;
    public WgpuLimits* RequiredLimits;
    public WgpuQueueDescriptor DefaultQueue;
    public WgpuDeviceLostCallbackInfo DeviceLostCallbackInfo;
    public WgpuUncapturedErrorCallbackInfo UncapturedErrorCallbackInfo;
}
