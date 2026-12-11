using System.Runtime.CompilerServices;

namespace Sharplight.Runtime;

/// <summary>
/// Linux host memory figures shared by every provider: /proc/meminfo fields and what this process's control group still lets it
/// allocate. The CPU provider reports them as its device's memory (#154), and GPUs on the host's memory (<see cref="UnifiedMemory"/>,
/// #2869) count them as their reclaimable free memory. Every query returns null where it cannot be read (other systems, an unreadable
/// /proc).
/// </summary>
internal static class HostMemory
{
    /// <summary>The meminfo file the figures are read from.</summary>
    private const string MemInfoPath = "/proc/meminfo";

    /// <summary>
    /// Host memory this process may use, in bytes: the smaller of /proc/meminfo's MemTotal and the memory limit of its control group
    /// (containers: <c>free</c> and /proc/meminfo show the whole machine, the OOM killer enforces the cgroup limit). Null when unknown.
    /// </summary>
    public static long? Total()
    {
        long? machine = MemInfo("MemTotal");
        long? limit = CgroupLimit()?.Limit;
        return machine is null ? limit : limit is null ? machine : Math.Min(machine.Value, limit.Value);
    }

    /// <summary>
    /// Host memory this process can still allocate, in bytes: /proc/meminfo's MemAvailable (free memory plus the page cache and other
    /// memory the kernel reclaims at once), bounded by what the control group's limit leaves (its usage minus reclaimable file cache,
    /// see <see cref="ReclaimableFileCache"/>). Null when unknown.
    /// </summary>
    public static long? Available()
    {
        long? machine = MemInfo("MemAvailable");
        if (CgroupLimit() is not { } cgroup)
        {
            return machine;
        }

        long left = Math.Max(0, cgroup.Limit - cgroup.Usage + cgroup.Reclaimable);
        return machine is null ? left : Math.Min(machine.Value, left);
    }

    /// <summary>Reads a /proc/meminfo field in bytes (Linux); null elsewhere or when the field is missing.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long? MemInfo(string key)
    {
        try
        {
            return File.Exists(MemInfoPath) ? MemInfoField(File.ReadLines(MemInfoPath), key) : null;
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            // Informational only: an unreadable /proc must not prevent a provider from working.
            return null;
        }
    }

    /// <summary>The field <paramref name="key"/> of meminfo text (<c>MemAvailable:   123456 kB</c>) in bytes; null when absent or malformed.</summary>
    /// <param name="lines">The lines of /proc/meminfo.</param>
    /// <param name="key">The field name without the colon.</param>
    internal static long? MemInfoField(IEnumerable<string> lines, string key)
    {
        foreach (var line in lines)
        {
            if (line.Length > key.Length && line[key.Length] == ':' && line.StartsWith(key, StringComparison.Ordinal))
            {
                var parts = line[(key.Length + 1)..].Split(' ', StringSplitOptions.RemoveEmptyEntries);
                return parts.Length > 0 && long.TryParse(parts[0], out long kib) ? kib * 1024 : null;
            }
        }

        return null;
    }

    /// <summary>
    /// The clean page cache a control group's usage includes, which the kernel reclaims before it runs out of memory: active and inactive
    /// file pages less the dirty pages and those under writeback (cgroup v1: the <c>total_</c> counters). Active file pages count too: a
    /// model file read or mapped a moment ago sits on the active list, and leaving it out made a pod whose usage was mostly cache look full.
    /// </summary>
    /// <param name="stat">Reads one counter of the group's memory.stat in bytes; null when absent.</param>
    /// <param name="cgroupV1">Whether the counters are cgroup v1's.</param>
    internal static long ReclaimableFileCache(Func<string, long?> stat, bool cgroupV1)
    {
        string prefix = cgroupV1 ? "total_" : "";
        long clean = (stat(prefix + "active_file") ?? 0) + (stat(prefix + "inactive_file") ?? 0)
            - (stat(prefix + (cgroupV1 ? "dirty" : "file_dirty")) ?? 0) - (stat(prefix + (cgroupV1 ? "writeback" : "file_writeback")) ?? 0);
        return Math.Max(0, clean);
    }

    /// <summary>The tightest memory limit of this process's cgroup (v2, or v1) with its usage and reclaimable file cache; null without one.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static (long Limit, long Usage, long Reclaimable)? CgroupLimit()
    {
        try
        {
            if (!OperatingSystem.IsLinux())
            {
                return null;
            }

            // cgroup v2: the process's own group and its ancestors; the tightest limit applies.
            string? relative = File.Exists("/proc/self/cgroup")
                ? File.ReadLines("/proc/self/cgroup").FirstOrDefault(line => line.StartsWith("0::", StringComparison.Ordinal))?[3..]
                : null;
            if (relative is not null)
            {
                (long, long, long)? best = null;
                for (string? dir = "/sys/fs/cgroup" + relative.TrimEnd('/'); dir is not null && dir.StartsWith("/sys/fs/cgroup", StringComparison.Ordinal); dir = Path.GetDirectoryName(dir))
                {
                    string max = Path.Combine(dir, "memory.max");
                    if (File.Exists(max) && long.TryParse(File.ReadAllText(max).Trim(), out long limit))
                    {
                        long usage = ReadLong(Path.Combine(dir, "memory.current")) ?? 0;
                        string stat = Path.Combine(dir, "memory.stat");
                        long reclaimable = ReclaimableFileCache(key => ReadStat(stat, key), cgroupV1: false);
                        if (best is null || limit - usage + reclaimable < best.Value.Item1 - best.Value.Item2 + best.Value.Item3)
                        {
                            best = (limit, usage, reclaimable);
                        }
                    }
                }

                if (best is not null)
                {
                    return best;
                }
            }

            // cgroup v1: an unlimited group reports a huge limit.
            long? v1 = ReadLong("/sys/fs/cgroup/memory/memory.limit_in_bytes");
            if (v1 is { } v1Limit && v1Limit < long.MaxValue / 2)
            {
                return (v1Limit, ReadLong("/sys/fs/cgroup/memory/memory.usage_in_bytes") ?? 0,
                    ReclaimableFileCache(key => ReadStat("/sys/fs/cgroup/memory/memory.stat", key), cgroupV1: true));
            }
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or FormatException)
        {
            // Informational only: an unreadable cgroup file leaves the machine's figures.
        }

        return null;
    }

    private static long? ReadLong(string path) => File.Exists(path) && long.TryParse(File.ReadAllText(path).Trim(), out long value) ? value : null;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long? ReadStat(string path, string key)
    {
        if (!File.Exists(path))
        {
            return null;
        }

        foreach (var line in File.ReadLines(path))
        {
            if (line.StartsWith(key + " ", StringComparison.Ordinal) && long.TryParse(line.AsSpan(key.Length + 1), out long value))
            {
                return value;
            }
        }

        return null;
    }
}
