namespace Sharplight.WebGpu.Interop;

/// <summary>Generic success or error result. Values from <c>webgpu.h</c>.</summary>
internal enum WgpuStatus
{
    Success = 0x00000001,
    Error = 0x00000002,
}
