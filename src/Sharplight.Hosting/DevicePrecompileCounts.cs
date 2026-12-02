namespace Sharplight.Hosting;

/// <summary>The precompilation of a model for one device (<see cref="ModelPrecompileResult"/>).</summary>
public sealed record DevicePrecompileCounts
{
    /// <summary>The device id (<c>provider:index</c>).</summary>
    public required string DeviceId { get; init; }

    /// <summary>The device name.</summary>
    public required string DeviceName { get; init; }

    /// <summary>Kernels of the model in the provider's portable code; 0 for providers without precompilable code (the CPU).</summary>
    public int Kernels { get; init; }

    /// <summary>Kernels found in the sets stored with the model (a <c>.slm</c> package).</summary>
    public int KernelsFromModel { get; init; }

    /// <summary>Kernels found in the artifact store.</summary>
    public int KernelsFromStore { get; init; }

    /// <summary>Kernels compiled now.</summary>
    public int KernelsCompiled => Math.Max(0, Kernels - KernelsFromModel - KernelsFromStore);

    /// <summary>Kernels with device code; 0 when the provider or device has no device stage.</summary>
    public int DevicePrograms { get; init; }

    /// <summary>Device programs that were stored already; null when the driver keeps its own cache and does not tell (a Vulkan pipeline cache).</summary>
    public int? DeviceProgramsReused { get; init; } = 0;

    /// <summary>Bytes of the device code (0 when it lives in a driver cache).</summary>
    public long DeviceCodeBytes { get; init; }

    /// <summary>Time of the portable stage (kernels).</summary>
    public TimeSpan PortableTime { get; init; }

    /// <summary>Time of the device stage.</summary>
    public TimeSpan DeviceTime { get; init; }
}
