namespace Sharplight.WebGpu.Interop;

/// <summary>Optional instance feature. Values from <c>webgpu.h</c>.</summary>
internal enum WgpuInstanceFeatureName
{
    TimedWaitAny = 0x00000001,
    ShaderSourceSPIRV = 0x00000002,
    MultipleDevicesPerAdapter = 0x00000003,
}
