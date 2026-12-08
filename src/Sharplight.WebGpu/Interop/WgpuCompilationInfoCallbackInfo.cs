using System.Runtime.InteropServices;

namespace Sharplight.WebGpu.Interop;

/// <summary>Mirror of <c>WGPUCompilationInfoCallbackInfo</c> in <c>webgpu.h</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct WgpuCompilationInfoCallbackInfo
{
    public WgpuChainedStruct* NextInChain;
    public WgpuCallbackMode Mode;
    public delegate* unmanaged[Cdecl]<WgpuCompilationInfoRequestStatus, WgpuCompilationInfo*, nint, nint, void> Callback;
    public nint Userdata1;
    public nint Userdata2;
}
