namespace Sharplight.WebGpu.Interop;

/// <summary>Result of a device request. Values from <c>webgpu.h</c>.</summary>
internal enum WgpuRequestDeviceStatus
{
    Success = 0x00000001,
    CallbackCancelled = 0x00000002,
    Error = 0x00000003,
}
