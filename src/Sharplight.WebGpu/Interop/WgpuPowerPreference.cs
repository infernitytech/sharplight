namespace Sharplight.WebGpu.Interop;

/// <summary>Adapter selection hint. Values from <c>webgpu.h</c>.</summary>
internal enum WgpuPowerPreference
{
    Undefined = 0x00000000,
    LowPower = 0x00000001,
    HighPerformance = 0x00000002,
}
