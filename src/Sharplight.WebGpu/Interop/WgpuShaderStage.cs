namespace Sharplight.WebGpu.Interop;

/// <summary>Shader stage visibility flags. Values from <c>webgpu.h</c> (64-bit flags).</summary>
[Flags]
internal enum WgpuShaderStage : ulong
{
    None = 0x0,
    Vertex = 0x1,
    Fragment = 0x2,
    Compute = 0x4,
}
