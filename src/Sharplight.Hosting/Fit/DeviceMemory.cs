namespace Sharplight.Hosting.Fit;

/// <summary>Free and total memory of one physical device, as a load decision sees it.</summary>
/// <param name="Id">Device id (<c>provider:index</c>).</param>
/// <param name="Name">Device name.</param>
/// <param name="IsGpu">A GPU (else the CPU, whose memory is the system memory).</param>
/// <param name="TotalBytes">Memory the device has.</param>
/// <param name="FreeBytes">Memory this app can still allocate (other applications' and the resident models' use already taken off).</param>
/// <param name="IsExact">The driver reports the free memory (else it is this app's own tally).</param>
/// <param name="CapacityBytes">
/// Memory this app could hold on the device: its own use plus <paramref name="FreeBytes"/> (see <see cref="Sharplight.Runtime.DeviceMemoryInfo.Capacity"/>);
/// 0 when unknown, then <see cref="UsableBytes"/> is <paramref name="TotalBytes"/>.
/// </param>
public sealed record DeviceMemory(string Id, string Name, bool IsGpu, long TotalBytes, long FreeBytes, bool IsExact, long CapacityBytes = 0)
{
    /// <summary>
    /// Which figure <see cref="UsableBytes"/> is: <see cref="FitMemoryMode.Installed"/> (default) the capacity or installed memory,
    /// <see cref="FitMemoryMode.Available"/> only <see cref="FreeBytes"/>.
    /// </summary>
    public FitMemoryMode Mode { get; init; }

    /// <summary>
    /// What this app may still place on the device within the device's stable budget, when the provider reports one
    /// (<see cref="Sharplight.Runtime.DeviceMemoryInfo.StableAvailable"/>: on unified memory the GPU's working set less this app's use);
    /// null otherwise. Unlike <see cref="FreeBytes"/>, which on unified memory counts only the free, inactive and purgeable pages of the
    /// moment, it does not move with other applications and the file cache (#1263).
    /// </summary>
    public long? StableFreeBytes { get; init; }

    /// <summary>
    /// Memory kept free on this device, when it has its own figure (<see cref="SharplightHostingOptions.ReserveFor"/>: e.g. 512 MiB on
    /// unified-memory Metal); null for <see cref="FitQuery.ReserveBytes"/>.
    /// </summary>
    public long? ReserveBytes { get; init; }

    /// <summary>
    /// The free memory a load decision counts: <see cref="StableFreeBytes"/> when known and larger, else <see cref="FreeBytes"/> (within
    /// <see cref="TotalBytes"/> when that is known). A model that fits this figure but not <see cref="FreeBytes"/> is
    /// <see cref="DeviceFit.IsTight"/>: the operating system has to reclaim memory for it.
    /// </summary>
    public long PlanningFreeBytes => StableFreeBytes is { } stable && stable > FreeBytes
        ? (TotalBytes > 0 ? Math.Max(FreeBytes, Math.Min(stable, TotalBytes)) : stable)
        : FreeBytes;

    /// <summary>
    /// What a model can use on this device. <see cref="FitMemoryMode.Installed"/>: once the app's own models are unloaded,
    /// <see cref="CapacityBytes"/> when known, else <see cref="TotalBytes"/>. <see cref="FitMemoryMode.Available"/>: <see cref="PlanningFreeBytes"/>,
    /// the memory that is free now (on unified memory within the stable budget, #1263). "Fits this machine" decisions use it.
    /// </summary>
    public long UsableBytes => Mode == FitMemoryMode.Available
        ? (TotalBytes > 0 ? Math.Min(PlanningFreeBytes, TotalBytes) : PlanningFreeBytes)
        : CapacityBytes > 0 ? Math.Min(CapacityBytes, TotalBytes) : TotalBytes;

    /// <summary>
    /// <see cref="FreeBytes"/> is only the installed memory: no driver or operating system figure stands behind it, so what other
    /// applications hold is not taken off and <see cref="FitMemoryMode.Available"/> counts the whole device.
    /// </summary>
    public bool IsFreeUnknown => !IsExact && FreeBytes >= TotalBytes;

    /// <summary>This entry with <see cref="Mode"/> set to <paramref name="mode"/>.</summary>
    /// <param name="mode">The figure <see cref="UsableBytes"/> counts.</param>
    public DeviceMemory In(FitMemoryMode mode) => Mode == mode ? this : this with { Mode = mode };
}
