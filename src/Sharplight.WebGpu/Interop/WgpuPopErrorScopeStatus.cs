namespace Sharplight.WebGpu.Interop;

/// <summary>Result of popping an error scope. Values from <c>webgpu.h</c>.</summary>
internal enum WgpuPopErrorScopeStatus
{
    Success = 0x00000001,
    CallbackCancelled = 0x00000002,
    Error = 0x00000003,
}
