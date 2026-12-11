namespace Sharplight.Runtime;

/// <summary>
/// Free memory of GPUs on the host's own memory (integrated / unified-memory devices such as NVIDIA's DGX Spark GB10 and Jetson, #2869):
/// their driver's free figure (CUDA's <c>cuMemGetInfo</c>, Vulkan's memory budget) leaves out the page cache and other memory the kernel
/// reclaims at once, so after reading a model file "free" looks far smaller than what can be allocated. NVIDIA's DGX Spark guidance counts
/// /proc/meminfo's MemAvailable instead; providers report it as <see cref="DeviceMemoryInfo.StableAvailable"/> (what placements admit a
/// load against, as Metal does for unified memory, #1263) and as <see cref="DeviceMemoryInfo.HostAvailable"/>. Provider-neutral: a provider
/// decides whether its device is integrated and passes what its own limits leave.
/// </summary>
/// <remarks>
/// SwapFree is not counted (NVIDIA's reference implementation adds it): swapping other processes out to make room for a model is slow
/// and the figure it gives is no memory a load can count on; MemAvailable alone covers the page cache. Nor are free huge pages, which only
/// hugetlbfs mappings can use. Device allocations of this process already count as used in MemAvailable (they are the host's pages), so
/// nothing is taken off twice. Other systems than Linux read no host figure, and the devices report their driver's figures unchanged.
/// </remarks>
internal static class UnifiedMemory
{
    /// <summary>The opt-out switch: <c>SHARPLIGHT_UNIFIED_MEMAVAILABLE=0</c> counts only the driver's free memory on integrated devices.</summary>
    public const string Toggle = "SHARPLIGHT_UNIFIED_MEMAVAILABLE";

    /// <summary>Whether integrated devices count the host's MemAvailable (on unless <see cref="Toggle"/> is off; like every toggle, fixed once read).</summary>
    public static bool Enabled => FeatureToggles.ReadBool(Toggle) ?? true;

    /// <summary>
    /// <paramref name="info"/> of an integrated device with the host's figures (<see cref="HostMemory.Available"/>, <see cref="Enabled"/>);
    /// see <see cref="Apply(DeviceMemoryInfo, long, long, long?, bool)"/>.
    /// </summary>
    /// <param name="info">The driver's figures.</param>
    /// <param name="room">What the device's own limits still leave this process (budget, memory cap and total less its allocations).</param>
    /// <param name="reusable">Device memory this process holds for reuse that the driver figure counts as free (CUDA's loaded kernels).</param>
    public static DeviceMemoryInfo Apply(DeviceMemoryInfo info, long room, long reusable = 0)
        => Apply(info, room, reusable, HostMemory.Available(), Enabled);

    /// <summary>
    /// <paramref name="info"/> with <see cref="DeviceMemoryInfo.HostAvailable"/> = <paramref name="hostAvailable"/> and, when
    /// <paramref name="enabled"/>, <see cref="DeviceMemoryInfo.StableAvailable"/> = min(host + reusable, room): the host's reclaimable memory
    /// within the device's limits. Unchanged when the host figure is unknown.
    /// </summary>
    /// <param name="info">The driver's figures.</param>
    /// <param name="room">What the device's own limits still leave this process.</param>
    /// <param name="reusable">Device memory this process keeps for reuse (counted as available by the driver figure too).</param>
    /// <param name="hostAvailable">The host's MemAvailable within this process's control group; null when unknown.</param>
    /// <param name="enabled">Whether the host figure counts (<see cref="Enabled"/>); off, it is only reported.</param>
    internal static DeviceMemoryInfo Apply(DeviceMemoryInfo info, long room, long reusable, long? hostAvailable, bool enabled)
    {
        if (hostAvailable is not { } host)
        {
            return info;
        }

        var reported = info with { HostAvailable = host };
        return enabled ? reported with { StableAvailable = Math.Max(0, Math.Min(host + reusable, room)) } : reported;
    }

    /// <summary>
    /// A sentence for a refused load on a device with a host figure: the driver's free memory against the host's MemAvailable and, when the
    /// latter would have held <paramref name="needed"/> bytes but did not count (<see cref="Toggle"/> off), that the difference is page
    /// cache. Empty for devices without a host figure.
    /// </summary>
    /// <param name="device">The device's name for the sentence.</param>
    /// <param name="info">The device's figures.</param>
    /// <param name="needed">The bytes the load needed on the device (reserve included).</param>
    public static string RefusalNote(string device, DeviceMemoryInfo info, long needed)
    {
        if (info.HostAvailable is not { } host)
        {
            return "";
        }

        string figures = $" {device} shares the host's memory: the driver reports {info.Available / 1048576} MiB free, /proc/meminfo's MemAvailable is {host / 1048576} MiB";
        if (info.StableAvailable is not null)
        {
            return figures + " (counted: page cache the kernel reclaims is free memory there).";
        }

        return host >= needed
            ? figures + $", enough for the load: the difference is page cache (e.g. model files read recently) the kernel would reclaim. {Toggle}=0 makes loads count only the driver's figure; unset it to count MemAvailable."
            : figures + ".";
    }
}
