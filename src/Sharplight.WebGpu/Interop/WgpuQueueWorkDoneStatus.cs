namespace Sharplight.WebGpu.Interop;

/// <summary>Result of waiting for submitted work. Values from <c>webgpu.h</c>.</summary>
internal enum WgpuQueueWorkDoneStatus
{
    Success = 0x00000001,
    CallbackCancelled = 0x00000002,
    Error = 0x00000003,
}
