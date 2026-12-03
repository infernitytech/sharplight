namespace Sharplight.Hosting.Fit;

/// <summary>
/// Where and how <see cref="IModelHostManager.PlanFit(Runtime.ModelFootprint, FitPlacement?)"/> places a footprint: the devices, whether layers may
/// run on the CPU and experts stay on disk, and which memory counts as usable. The defaults are the host's default device and memory mode.
/// </summary>
public sealed record FitPlacement
{
    /// <summary>The device specification (<see cref="DeviceSpecifications"/>); null = the host's default device (<see cref="HostedModelTuning.Device"/> of the defaults).</summary>
    public string? Device { get; init; }

    /// <summary>Layers that do not fit may run on the CPU.</summary>
    public bool CpuOffload { get; init; }

    /// <summary>Routed experts that do not fit host memory may stay on disk (with <see cref="CpuOffload"/>).</summary>
    public bool ExpertsOnDisk { get; init; }

    /// <summary>
    /// Which memory counts as usable (<see cref="DeviceMemory.UsableBytes"/>, also for the <c>auto</c> device choice): the installed memory / capacity,
    /// or only what is free now; null = <see cref="SharplightHostingOptions.FitMemory"/>.
    /// </summary>
    public FitMemoryMode? MemoryMode { get; init; }
}
