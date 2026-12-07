namespace Sharplight.WebGpu.Interop;

/// <summary>Why a device was lost. Values from <c>webgpu.h</c>.</summary>
internal enum WgpuDeviceLostReason
{
    Unknown = 0x00000001,
    Destroyed = 0x00000002,
    CallbackCancelled = 0x00000003,
    FailedCreation = 0x00000004,
}
