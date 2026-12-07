namespace Sharplight.WebGpu.Interop;

/// <summary>Buffer map mode flags. Values from <c>webgpu.h</c> (64-bit flags).</summary>
[Flags]
internal enum WgpuMapMode : ulong
{
    None = 0x0,
    Read = 0x1,
    Write = 0x2,
}
