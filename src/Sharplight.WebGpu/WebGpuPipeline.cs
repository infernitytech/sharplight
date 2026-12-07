namespace Sharplight.WebGpu;

/// <summary>
/// A kernel's compute pipeline and the bind group layout of its bindings (parameters at 0, buffer slots from 1), with the slots it binds
/// read-only (bit k = slot k; <see cref="WgslSlotSpecialization"/>).
/// </summary>
internal sealed record WebGpuPipeline(nint Pipeline, nint Layout, uint ReadOnlySlots = 0);
