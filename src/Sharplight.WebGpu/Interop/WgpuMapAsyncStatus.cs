namespace Sharplight.WebGpu.Interop;

/// <summary>Result of a buffer map request. Values from <c>webgpu.h</c>.</summary>
internal enum WgpuMapAsyncStatus
{
    Success = 0x00000001,
    CallbackCancelled = 0x00000002,
    Error = 0x00000003,
    Aborted = 0x00000004,
}
