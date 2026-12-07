namespace Sharplight.WebGpu;

/// <summary>A WebGPU buffer of a segment and its size in bytes (a multiple of 4).</summary>
internal sealed record WebGpuBuffer(nint Handle, ulong Size);
