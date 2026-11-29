namespace Sharplight.Cpu;

/// <summary>
/// What the CPU provider knows about the cache topology of the processors the process may run on. On Linux it reads the
/// affinity list (<c>/proc/self/status</c>) and each allowed CPU's last-level cache (<c>/sys/devices/system/cpu/cpuN/cache</c>);
/// elsewhere, or when those files are missing, nothing is known and <see cref="SingleLastLevelCache"/> is false.
/// </summary>
internal static class CpuTopology
{
    private static readonly Lazy<bool> s_singleLastLevelCache = new(DetectSingleLastLevelCache);
    private static readonly Lazy<long> s_lastLevelCacheBytes = new(DetectLastLevelCacheBytes);

    /// <summary>Last-level cache size assumed when sysfs does not tell (16 MiB: a small desktop L3).</summary>
    public const long DefaultLastLevelCacheBytes = 16L << 20;

    /// <summary>
    /// True when every CPU the process may run on shares one last-level cache (one L3: a single-CCD Ryzen, a process pinned to
    /// one CCD, a monolithic die). Kernels whose tasks re-read each other's operands (Winograd's transformed weights and input
    /// patches) only pay off then on a multi-CCD part, where half of those reads cross to the other CCD's L3.
    /// </summary>
    public static bool SingleLastLevelCache => s_singleLastLevelCache.Value;

    /// <summary>
    /// Bytes of one last-level cache instance the process runs on: the smallest highest-level cache of the allowed CPUs (one CCD's
    /// L3 on a Ryzen, also when the process spans several), or <see cref="DefaultLastLevelCacheBytes"/> when unknown.
    /// </summary>
    public static long LastLevelCacheBytes => s_lastLevelCacheBytes.Value;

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

    private static bool DetectSingleLastLevelCache()
    {
        try
        {
            if (!OperatingSystem.IsLinux())
            {
                return false;
            }

            string? allowed = null;
            foreach (string line in File.ReadLines("/proc/self/status"))
            {
                if (line.StartsWith("Cpus_allowed_list:", StringComparison.Ordinal))
                {
                    allowed = line["Cpus_allowed_list:".Length..].Trim();
                    break;
                }
            }

            if (allowed is null)
            {
                return false;
            }

            string? shared = null;
            foreach (int cpu in ParseList(allowed))
            {
                string? mine = LastLevelCacheCpus(cpu);
                if (mine is null)
                {
                    return false;
                }

                if (shared is null)
                {
                    shared = mine;
                }
                else if (shared != mine)
                {
                    return false;
                }
            }

            return shared is not null;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or FormatException)
        {
            return false;
        }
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
