using Sharplight.Hosting.Fit;

namespace Sharplight.Hosting.Recommendation;

/// <summary>What the machine offers a model: the best GPU, system memory and the free disk space where models are stored.</summary>
/// <param name="GpuName">The name of the GPU models would run on, or null without one.</param>
/// <param name="GpuMemoryBytes">Memory of that GPU (0 without one).</param>
/// <param name="GpuDeviceId">The id of that GPU, or null without one.</param>
/// <param name="GpuCount">How many GPUs the machine offers.</param>
/// <param name="SystemMemoryBytes">System memory the process may use (the container limit when there is one; 0 when unknown).</param>
/// <param name="FreeDiskBytes">Free space where models are stored, or null when it could not be read.</param>
/// <param name="GpuUsableBytes">What a model could occupy on the GPU once the application's own models are unloaded (a configured cap taken off); 0 when unknown.</param>
/// <param name="GpuFreeBytes">What can be allocated on the GPU now (other applications' use taken off), or null when the driver does not say.</param>
/// <param name="GpuIsUnified">The GPU shares system memory, so GPU and CPU models draw on one pool.</param>
/// <param name="SystemFreeBytes">System memory that can be allocated now, or null when unknown.</param>
public sealed record MachineProfile(string? GpuName, long GpuMemoryBytes, string? GpuDeviceId, int GpuCount, long SystemMemoryBytes, long? FreeDiskBytes,
    long GpuUsableBytes = 0, long? GpuFreeBytes = null, bool GpuIsUnified = false, long? SystemFreeBytes = null)
{
    /// <summary>A GPU with memory is available.</summary>
    public bool HasGpu => GpuMemoryBytes > 0;

    /// <summary>The GPU memory a model can really get: the usable capacity, less what other applications hold now.</summary>
    public long GpuAvailableBytes
    {
        get
        {
            if (!HasGpu)
            {
                return 0;
            }

            long usable = GpuUsableBytes > 0 ? Math.Min(GpuUsableBytes, GpuMemoryBytes) : GpuMemoryBytes;
            return GpuFreeBytes is { } free ? Math.Min(usable, Math.Max(0, free)) : usable;
        }
    }

    /// <summary>The system memory a model can really get on the CPU: the limit, less what is in use now.</summary>
    public long SystemAvailableBytes => SystemFreeBytes is { } free && SystemMemoryBytes > 0 ? Math.Min(SystemMemoryBytes, Math.Max(0, free))
        : SystemFreeBytes is { } onlyFree ? Math.Max(0, onlyFree) : SystemMemoryBytes;

    /// <summary>
    /// Describes a machine from its devices and, with <paramref name="memory"/>, their usable and free memory. The GPU models would run on is
    /// a discrete one before a unified one, then the one with the most free, usable and installed memory. The system memory is capped by the
    /// process's memory limit (a container's cgroup limit).
    /// </summary>
    /// <param name="devices">The physical devices (one entry per device).</param>
    /// <param name="memory">Live memory of the devices, matched by id; null (or a device without an entry) uses the installed memory only.</param>
    /// <param name="freeDiskBytes">Free space where models are stored (<see cref="FreeDiskSpace"/>), or null when unknown.</param>
    /// <returns>The machine.</returns>
    public static MachineProfile Describe(IReadOnlyList<MachineDevice> devices, IReadOnlyList<DeviceMemory>? memory = null, long? freeDiskBytes = null)
    {
        ArgumentNullException.ThrowIfNull(devices);
        var gpus = devices.Where(device => device.IsGpu).ToList();
        DeviceMemory? Live(MachineDevice device) => memory?.FirstOrDefault(entry => entry.Id == device.Id);
        long Usable(MachineDevice device) => Live(device) is { } live ? live.UsableBytes : device.TotalBytes;
        long Free(MachineDevice device) => Live(device) is { } live ? Math.Min(live.UsableBytes, live.FreeBytes) : device.TotalBytes;
        var best = gpus.OrderBy(device => device.IsUnified ? 1 : 0).ThenByDescending(Free).ThenByDescending(Usable).ThenByDescending(device => device.TotalBytes).FirstOrDefault();
        long system = devices.Where(device => !device.IsGpu).Select(device => device.TotalBytes).DefaultIfEmpty(0).Max();

        // The container's limit (cgroup) is what the process can really get, whatever the host has.
        long limit = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
        if (limit > 0)
        {
            system = system > 0 ? Math.Min(system, limit) : limit;
        }

        long? systemFree = memory?.Where(entry => !entry.IsGpu).Select(entry => (long?)entry.FreeBytes).FirstOrDefault();
        var live = best is null ? null : Live(best);
        return new MachineProfile(best?.Name, best?.TotalBytes ?? 0, best?.Id, gpus.Count, system, freeDiskBytes,
            live is null ? 0 : live.UsableBytes, live?.FreeBytes, best?.IsUnified == true, systemFree);
    }

    /// <summary>The free space of the disk holding <paramref name="directory"/> (its nearest existing parent when it does not exist yet).</summary>
    /// <param name="directory">The directory, e.g. a model store.</param>
    /// <returns>The free bytes, or null when they cannot be read.</returns>
    public static long? FreeDiskSpace(string directory)
    {
        ArgumentNullException.ThrowIfNull(directory);
        try
        {
            string? existing = Path.GetFullPath(directory);
            while (existing is not null && !Directory.Exists(existing))
            {
                existing = Path.GetDirectoryName(existing);
            }

            return existing is null ? null : new DriveInfo(existing).AvailableFreeSpace;
        }
        catch (Exception error) when (error is IOException or ArgumentException or UnauthorizedAccessException or NotSupportedException)
        {
            return null;
        }
    }
}
