using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPURequestAdapterCallbackInfo</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuRequestAdapterCallbackInfo
{
    public WgpuChainedStruct* NextInChain;
    public WgpuCallbackMode Mode;
    public delegate* unmanaged[Cdecl]<WgpuRequestAdapterStatus, nint, WgpuStringView, nint, nint, void> Callback;
    public nint Userdata1;
    public nint Userdata2;
}
