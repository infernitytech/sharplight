using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUQueueWorkDoneCallbackInfo</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuQueueWorkDoneCallbackInfo
{
    public WgpuChainedStruct* NextInChain;
    public WgpuCallbackMode Mode;
    public delegate* unmanaged[Cdecl]<WgpuQueueWorkDoneStatus, WgpuStringView, nint, nint, void> Callback;
    public nint Userdata1;
    public nint Userdata2;
}
