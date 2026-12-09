namespace Sharplight.WebGpu;

/// <summary>
/// A kernel's compute pipeline and the bind group layout of its bindings (parameters at 0, buffer slots 1 to <paramref name="StorageBindings"/>),
/// with the slots it binds read-only (bit k = slot k; <see cref="WgslSlotSpecialization"/>).
/// </summary>
/// <param name="Pipeline">The pipeline handle.</param>
/// <param name="Layout">The bind group layout handle.</param>
/// <param name="StorageBindings">The buffer slots of the layout (#2188: the launch's buffer count where the unused slots were removed).</param>
/// <param name="ReadOnlySlots">The slots bound read-only.</param>
/// <param name="ImmediateBytes">
/// The bytes of the launch's parameter block the kernel reads as immediate data (#2292, <see cref="WgslImmediates"/>; the layout then has no
/// binding 0), or 0 when it reads them from the parameter buffer at binding 0.
/// </param>
/// <param name="TransitionBindings">
/// Read-only bindings after the buffer slots that the kernel does not read (#2641): the buffers of a barrier batch's transition, bound by the
/// batch's first launch instead of a transition dispatch (<see cref="WebGpuDevice.Pipeline"/>).
/// </param>
internal sealed record WebGpuPipeline(nint Pipeline, nint Layout, int StorageBindings, uint ReadOnlySlots = 0, uint ImmediateBytes = 0, int TransitionBindings = 0);
