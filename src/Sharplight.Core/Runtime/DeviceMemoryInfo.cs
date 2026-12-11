namespace Sharplight.Runtime;

/// <summary>Memory figures of an opened device, in bytes.</summary>
/// <param name="Total">Physical capacity (device-local heap; system RAM for CPU).</param>
/// <param name="Budget">Most this process may use in total: the smaller of the configured cap and what the driver reports
/// as obtainable (which shrinks when other applications use the device).</param>
/// <param name="Usage">What this process uses now, as reported by the driver when <paramref name="IsExact"/>, else our own tally.</param>
/// <param name="UsedByUs">Bytes Sharplight allocated on this device instance (weights, state, activations, staging).</param>
/// <param name="IsExact">True when <paramref name="Budget"/>/<paramref name="Usage"/> come from the driver.</param>
public readonly record struct DeviceMemoryInfo(long Total, long Budget, long Usage, long UsedByUs, bool IsExact)
{
    /// <summary>Bytes this process can still allocate.</summary>
    public long Available => Math.Max(0, Budget - Usage);
    /// <summary>
    /// Bytes this process may still place on the device within its stable budget, when the provider reports one that differs from
    /// <see cref="Available"/>; null otherwise. On unified memory (Metal) <see cref="Available"/> is also bounded by the host's free,
    /// inactive and purgeable pages, which come and go with other applications and the file cache, while the operating system reclaims
    /// file-backed and inactive memory for a load that stays within the GPU's working set (<c>recommendedMaxWorkingSetSize</c>): this
    /// figure is that working set less what this process holds, the one placement admits a load against (#1263).
    /// </summary>
    /// <remarks>
    /// Integrated GPUs on Linux (CUDA, Vulkan; NVIDIA DGX Spark GB10, Jetson) report the host's MemAvailable here within the device's limits
    /// (<see cref="HostAvailable"/>, #2869): their driver's free figure leaves out the page cache the kernel reclaims at once.
    /// </remarks>
    public long? StableAvailable { get; init; }
    /// <summary>
    /// The host's available memory (/proc/meminfo's MemAvailable within this process's control group) on a device that allocates from the
    /// host's memory (integrated GPUs, #2869); null on other devices. Reported even where it does not count
    /// (<c>SHARPLIGHT_UNIFIED_MEMAVAILABLE=0</c>), so a refused load can name both figures.
    /// </summary>
    public long? HostAvailable { get; init; }
    /// <summary>What a load may place on the device: <see cref="StableAvailable"/> when reported (never below <see cref="Available"/>), else <see cref="Available"/>.</summary>
    public long PlanningAvailable => StableAvailable is { } stable ? Math.Max(stable, Available) : Available;
    /// <summary>
    /// Bytes this process could hold on the device now: what Sharplight holds plus what it can still allocate (other processes' use
    /// and configured caps taken off). The figure for "does this model fit", unlike <see cref="Total"/>, which counts memory other
    /// applications occupy. Counts <see cref="PlanningAvailable"/>, so on unified memory it does not move with the host's free pages.
    /// </summary>
    public long Capacity => Math.Min(Total > 0 ? Total : long.MaxValue, UsedByUs + PlanningAvailable);
    /// <inheritdoc/>
    public override string ToString() => $"total {Total / 1048576} MiB, budget {Budget / 1048576} MiB, used {Usage / 1048576} MiB (ours {UsedByUs / 1048576} MiB), available {Available / 1048576} MiB{(IsExact ? "" : " (estimate)")}{(StableAvailable is { } stable && stable > Available ? $", planning available {stable / 1048576} MiB" : "")}{(HostAvailable is { } host ? $", host MemAvailable {host / 1048576} MiB" : "")}";
}
