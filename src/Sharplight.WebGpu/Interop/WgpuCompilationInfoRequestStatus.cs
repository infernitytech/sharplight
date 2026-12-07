namespace Sharplight.WebGpu.Interop;

/// <summary>Result of a compilation info request. Values from <c>webgpu.h</c>.</summary>
internal enum WgpuCompilationInfoRequestStatus
{
    Success = 0x00000001,
    CallbackCancelled = 0x00000002,
}
