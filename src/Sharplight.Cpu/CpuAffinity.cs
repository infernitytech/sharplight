using System.Runtime.InteropServices;

namespace Sharplight.Cpu;

/// <summary>
/// Optional pinning of <see cref="CpuThreadPool"/> workers (<c>SHARPLIGHT_CPU_PIN</c>, Linux and Android; #622, benchmarks §285.1). Worker i
/// (participant i + 1) gets the (i + 1)-th entry of a fixed order of the allowed CPUs: one hardware thread per physical core first, taken
/// round robin over the last-level caches (so fewer threads than cores still use every CCD), SMT siblings after all cores. Participant p
/// thus runs on the same core (<c>core</c>) or CCD (<c>cache</c>: the worker may move within its L3's CPUs) op after op, and its range of
/// a loop split alike stays in that core's L2 / that CCD's L3. Entry 0 is left for the caller,
/// which is not pinned.
/// </summary>
internal static unsafe partial class CpuAffinity
{
    private const int MaskWords = 16; // 1024 CPUs

    /// <summary>Pinning mode: 0 = off (default), 1 = one CPU per worker, 2 = one last-level cache's CPUs per worker.</summary>
    public static readonly int Mode = DiagnosticSwitches.CpuPin switch
    {
        "core" or "1" => 1,
        "cache" or "l3" => 2,
        _ => 0,
    };

    private static readonly Lazy<int[][]?> s_sets = new(BuildSets);

    /// <summary>Pins the calling worker thread <paramref name="worker"/> per <see cref="Mode"/>; false when off or unsupported.</summary>
    public static bool PinWorker(int worker)
    {
        if (Mode == 0 || !CpuTopology.HasLinuxKernel || s_sets.Value is not { Length: > 0 } sets)
        {
            return false;
        }

        return SetCurrentThread(sets[(worker + 1) % sets.Length]);
    }

    /// <summary>The CPU set of each pinning slot (slot 0 = the caller's) for <see cref="Mode"/>, or null when unknown.</summary>
    internal static int[][]? BuildSets()
    {
        if (CpuTopology.PinOrder() is not { } order)
        {
            return null;
        }

        if (Mode != 2)
        {
            return order.Select(o => new[] { o.Cpu }).ToArray();
        }

        var byCache = order.GroupBy(o => o.Cache).ToDictionary(g => g.Key, g => g.Select(o => o.Cpu).Order().ToArray());
        return order.Select(o => byCache[o.Cache]).ToArray();
    }

    /// <summary>Sets the calling thread's affinity to <paramref name="cpus"/> (<c>sched_setaffinity(0, …)</c>).</summary>
    internal static bool SetCurrentThread(IReadOnlyList<int> cpus)
    {
        ulong* mask = stackalloc ulong[MaskWords];
        new Span<ulong>(mask, MaskWords).Clear();
        foreach (int cpu in cpus)
        {
            if ((uint)cpu >= MaskWords * 64)
            {
                return false;
            }

            mask[cpu >> 6] |= 1UL << (cpu & 63);
        }

        try
        {
            return SchedSetAffinity(0, MaskWords * sizeof(ulong), mask) == 0;
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            return false;
        }
    }

    [LibraryImport("libc", EntryPoint = "sched_setaffinity", SetLastError = true)]
    private static partial int SchedSetAffinity(int pid, nint size, ulong* mask);
}
