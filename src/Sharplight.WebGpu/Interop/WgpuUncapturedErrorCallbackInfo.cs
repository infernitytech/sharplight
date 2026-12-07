using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUUncapturedErrorCallbackInfo</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuUncapturedErrorCallbackInfo
{
    public WgpuChainedStruct* NextInChain;
    public delegate* unmanaged[Cdecl]<nint*, WgpuErrorType, WgpuStringView, nint, nint, void> Callback;
    public nint Userdata1;
    public nint Userdata2;
}
