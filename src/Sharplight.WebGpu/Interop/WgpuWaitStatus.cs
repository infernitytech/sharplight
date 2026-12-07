namespace Sharplight.WebGpu.Interop;

/// <summary>Result of waiting for futures. Values from <c>webgpu.h</c>.</summary>
internal enum WgpuWaitStatus
{
    Success = 0x00000001,
    TimedOut = 0x00000002,
    Error = 0x00000003,
}
