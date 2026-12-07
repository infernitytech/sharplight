namespace Sharplight.WebGpu.Interop;

/// <summary>Binding type of a buffer in a bind group layout. Values from <c>webgpu.h</c>.</summary>
internal enum WgpuBufferBindingType
{
    BindingNotUsed = 0x00000000,
    Undefined = 0x00000001,
    Uniform = 0x00000002,
    Storage = 0x00000003,
    ReadOnlyStorage = 0x00000004,
}
