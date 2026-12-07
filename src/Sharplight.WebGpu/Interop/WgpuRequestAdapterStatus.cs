namespace Sharplight.WebGpu.Interop;

/// <summary>Result of an adapter request. Values from <c>webgpu.h</c>.</summary>
internal enum WgpuRequestAdapterStatus
{
    Success = 0x00000001,
    CallbackCancelled = 0x00000002,
    Unavailable = 0x00000003,
    Error = 0x00000004,
}
