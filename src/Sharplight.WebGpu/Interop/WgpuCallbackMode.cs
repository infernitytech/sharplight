namespace Sharplight.WebGpu.Interop;

/// <summary>How a callback is delivered. Values from <c>webgpu.h</c>.</summary>
internal enum WgpuCallbackMode
{
    WaitAnyOnly = 0x00000001,
    AllowProcessEvents = 0x00000002,
    AllowSpontaneous = 0x00000003,
}
