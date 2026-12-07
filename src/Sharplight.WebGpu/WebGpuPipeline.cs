namespace Sharplight.WebGpu;

/// <summary>A kernel's compute pipeline and the bind group layout of its bindings (parameters at 0, buffer slots from 1).</summary>
internal sealed record WebGpuPipeline(nint Pipeline, nint Layout);
