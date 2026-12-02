namespace Sharplight.Hosting;

/// <summary>What <see cref="IModelHostManager.PrecompileAsync"/> did, over every device of the model's placement.</summary>
public sealed record ModelPrecompileResult
{
    /// <summary>One entry per device.</summary>
    public required IReadOnlyList<DevicePrecompileCounts> Devices { get; init; }

    /// <summary>Kernels of the model (portable code), summed over the devices.</summary>
    public int Kernels => Devices.Sum(d => d.Kernels);

    /// <summary>Kernels that were compiled now; the others were found stored.</summary>
    public int KernelsCompiled => Devices.Sum(d => d.KernelsCompiled);

    /// <summary>Kernels with device code (the driver's form).</summary>
    public int DevicePrograms => Devices.Sum(d => d.DevicePrograms);

    /// <summary>Device programs that were stored already; null when a driver keeps its own cache and does not tell.</summary>
    public int? DeviceProgramsReused => Devices.Any(d => d.DeviceProgramsReused is null) ? null : Devices.Sum(d => d.DeviceProgramsReused!.Value);

    /// <summary>Wall time of the whole precompilation.</summary>
    public required TimeSpan Duration { get; init; }

    /// <summary>The code went into the model's package (<see cref="ModelPrecompileOptions.StoreInPackage"/>).</summary>
    public bool StoredInPackage { get; init; }
}
