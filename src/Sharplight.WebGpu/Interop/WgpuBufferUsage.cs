namespace Sharplight.WebGpu.Interop;

/// <summary>Buffer usage flags. Values from <c>webgpu.h</c> (64-bit flags).</summary>
[Flags]
internal enum WgpuBufferUsage : ulong
{
    None = 0x0,
    MapRead = 0x1,
    MapWrite = 0x2,
    CopySrc = 0x4,
    CopyDst = 0x8,
    Index = 0x10,
    Vertex = 0x20,
    Uniform = 0x40,
    Storage = 0x80,
    Indirect = 0x100,
    QueryResolve = 0x200,
}
