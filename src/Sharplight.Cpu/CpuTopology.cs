namespace Sharplight.Cpu;

/// <summary>
/// What the CPU provider knows about the cache topology of the processors the process may run on. On Linux it reads the
/// affinity list (<c>/proc/self/status</c>) and each allowed CPU's last-level cache (<c>/sys/devices/system/cpu/cpuN/cache</c>);
/// elsewhere, or when those files are missing, nothing is known and the process counts as running on one last-level cache.
/// </summary>
internal static class CpuTopology
{
    private static readonly Lazy<long> s_lastLevelCacheBytes = new(DetectLastLevelCacheBytes);
    private static readonly Lazy<int[]?> s_cacheDomains = new(DetectCacheDomains);
    private static readonly Lazy<int> s_lastLevelCaches = new(() => s_cacheDomains.Value is { } map ? map.Max() + 1 : 1);

    /// <summary>Last-level cache size assumed when sysfs does not tell (16 MiB: a small desktop L3).</summary>
    public const long DefaultLastLevelCacheBytes = 16L << 20;

    /// <summary>
    /// Bytes of one last-level cache instance the process runs on: the smallest highest-level cache of the allowed CPUs (one CCD's
    /// L3 on a Ryzen, also when the process spans several), or <see cref="DefaultLastLevelCacheBytes"/> when unknown.
    /// </summary>
    public static long LastLevelCacheBytes => s_lastLevelCacheBytes.Value;

    /// <summary>
    /// Number of distinct last-level caches among the CPUs the process may run on (two on an unpinned two-CCD Ryzen, eight on
    /// an EPYC 7663 socket); 1 when they share one (a single-CCD part, a process pinned to one CCD, a monolithic die) or when
    /// nothing is known.
    /// </summary>
    public static int LastLevelCaches => s_lastLevelCaches.Value;

    /// <summary>
    /// Index (0 .. <see cref="LastLevelCaches"/> - 1) of the last-level cache of the CPU the calling thread runs on right now
    /// (<see cref="Thread.GetCurrentProcessorId"/>; 0 when unknown). The thread may move afterwards, so this only steers locality.
    /// </summary>
    public static int CurrentLastLevelCache()
    {
        if (s_cacheDomains.Value is not { } map)
        {
            return 0;
        }

        int cpu = Thread.GetCurrentProcessorId();
        return (uint)cpu < (uint)map.Length && map[cpu] >= 0 ? map[cpu] : 0;
    }

    /// <summary>
    /// CPU number → index of its last-level cache among the allowed CPUs' caches, numbered by first appearance in the
    /// affinity list (-1 for CPUs the process may not run on); null when unknown or when there is only one.
    /// </summary>
    private static int[]? DetectCacheDomains()
    {
        try
        {
            if (!OperatingSystem.IsLinux() || AllowedCpus() is not { } allowed)
            {
                return null;
            }

            int[] cpus = ParseList(allowed).ToArray();
            if (cpus.Length == 0)
            {
                return null;
            }

            var ids = new Dictionary<string, int>(StringComparer.Ordinal);
            var map = new int[cpus.Max() + 1];
            Array.Fill(map, -1);
            foreach (int cpu in cpus)
            {
                if (LastLevelCacheCpus(cpu) is not { } shared)
                {
                    return null;
                }

                if (!ids.TryGetValue(shared, out int id))
                {
                    id = ids.Count;
                    ids.Add(shared, id);
                }

                map[cpu] = id;
            }

            return ids.Count > 1 ? map : null;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or FormatException)
        {
            return null;
        }
    }

    private static long DetectLastLevelCacheBytes()
    {
        try
        {
            if (!OperatingSystem.IsLinux() || AllowedCpus() is not { } allowed)
            {
                return DefaultLastLevelCacheBytes;
            }

            long smallest = long.MaxValue;
            foreach (int cpu in ParseList(allowed))
            {
                long size = LastLevelCacheSize(cpu);
                if (size <= 0)
                {
                    return DefaultLastLevelCacheBytes;
                }

                smallest = Math.Min(smallest, size);
            }

            return smallest == long.MaxValue ? DefaultLastLevelCacheBytes : smallest;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or FormatException)
        {
            return DefaultLastLevelCacheBytes;
        }
    }

    /// <summary>The <c>Cpus_allowed_list</c> of <c>/proc/self/status</c>, or null.</summary>
    private static string? AllowedCpus()
    {
        foreach (string line in File.ReadLines("/proc/self/status"))
        {
            if (line.StartsWith("Cpus_allowed_list:", StringComparison.Ordinal))
            {
                return line["Cpus_allowed_list:".Length..].Trim();
            }
        }

        return null;
    }

    /// <summary>Bytes of the highest cache level of <paramref name="cpu"/> (sysfs <c>size</c>, e.g. <c>32768K</c>), or 0 when unknown.</summary>
    private static long LastLevelCacheSize(int cpu)
    {
        string? index = LastLevelCacheIndex(cpu);
        string sizeFile = index is null ? "" : Path.Combine(index, "size");
        if (index is null || !File.Exists(sizeFile))
        {
            return 0;
        }

        return ParseSize(File.ReadAllText(sizeFile));
    }

    /// <summary>A sysfs cache size such as <c>32768K</c> or <c>1M</c> in bytes (0 when unparsable).</summary>
    internal static long ParseSize(string text)
    {
        string t = text.Trim();
        long scale = 1;
        if (t.EndsWith('K'))
        {
            scale = 1L << 10;
        }
        else if (t.EndsWith('M'))
        {
            scale = 1L << 20;
        }
        else if (t.EndsWith('G'))
        {
            scale = 1L << 30;
        }

        string digits = scale == 1 ? t : t[..^1];
        return long.TryParse(digits, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out long v)
            ? v * scale
            : 0;
    }

    /// <summary>The <c>shared_cpu_list</c> of the highest cache level of <paramref name="cpu"/>, or null when unknown.</summary>
    private static string? LastLevelCacheCpus(int cpu)
    {
        string? index = LastLevelCacheIndex(cpu);
        return index is null ? null : File.ReadAllText(Path.Combine(index, "shared_cpu_list")).Trim();
    }

    /// <summary>The sysfs <c>cache/indexN</c> directory of the highest cache level of <paramref name="cpu"/>, or null when unknown.</summary>
    private static string? LastLevelCacheIndex(int cpu)
    {
        string dir = $"/sys/devices/system/cpu/cpu{cpu}/cache";
        if (!Directory.Exists(dir))
        {
            return null;
        }

        int bestLevel = -1;
        string? best = null;
        foreach (string index in Directory.EnumerateDirectories(dir, "index*"))
        {
            string levelFile = Path.Combine(index, "level");
            string listFile = Path.Combine(index, "shared_cpu_list");
            if (!File.Exists(levelFile) || !File.Exists(listFile))
            {
                continue;
            }

            int level = int.Parse(File.ReadAllText(levelFile).Trim(), System.Globalization.CultureInfo.InvariantCulture);
            if (level > bestLevel)
            {
                bestLevel = level;
                best = index;
            }
        }

        return best;
    }

    /// <summary>The CPUs of a Linux CPU list such as <c>0-7,16-23</c>.</summary>
    internal static IEnumerable<int> ParseList(string list)
    {
        foreach (string part in list.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            int dash = part.IndexOf('-');
            if (dash < 0)
            {
                yield return int.Parse(part, System.Globalization.CultureInfo.InvariantCulture);
                continue;
            }

            int lo = int.Parse(part[..dash], System.Globalization.CultureInfo.InvariantCulture);
            int hi = int.Parse(part[(dash + 1)..], System.Globalization.CultureInfo.InvariantCulture);
            for (int c = lo; c <= hi; c++)
            {
                yield return c;
            }
        }
    }
}
