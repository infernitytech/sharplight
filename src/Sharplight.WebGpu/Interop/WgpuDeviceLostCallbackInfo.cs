using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUDeviceLostCallbackInfo</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuDeviceLostCallbackInfo
{
    public WgpuChainedStruct* NextInChain;
    public WgpuCallbackMode Mode;
    public delegate* unmanaged[Cdecl]<nint*, WgpuDeviceLostReason, WgpuStringView, nint, nint, void> Callback;
    public nint Userdata1;
    public nint Userdata2;
}
