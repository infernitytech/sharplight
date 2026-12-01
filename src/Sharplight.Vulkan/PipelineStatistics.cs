using System.Diagnostics;

namespace Sharplight.Vulkan;

/// <summary>
/// What the process spent on driver pipelines, over all devices: creation, seeding of pipeline caches and saves of them. The Vulkan test
/// suite prints it at its end, so that MoltenVK's times are readable from CI (#581). Thread-safe.
/// </summary>
internal static class PipelineStatistics
{
    private static readonly Lock s_lock = new();
    private static int s_pipelines;
    private static int s_active;
    private static long s_busySince;
    private static long s_busyTicks;
    private static long s_summedTicks;
    private static long s_longestTicks;
    private static string s_longest = "";
    private static int s_seeds;
    private static long s_seedBytes;
    private static long s_seedTicks;
    private static int s_saveCalls;
    private static long s_saveTicks;

    /// <summary>A pipeline creation starts; returns its start time for <see cref="End"/>.</summary>
    public static long Begin()
    {
        long now = Stopwatch.GetTimestamp();
        lock (s_lock)
        {
            if (s_active++ == 0)
            {
                s_busySince = now;
            }
        }

        return now;
    }

    /// <summary>The creation that started at <paramref name="start"/> ended (or failed).</summary>
    public static void End(long start, string kernel)
    {
        long now = Stopwatch.GetTimestamp();
        lock (s_lock)
        {
            s_pipelines++;
            s_summedTicks += now - start;
            if (now - start > s_longestTicks)
            {
                s_longestTicks = now - start;
                s_longest = kernel;
            }

            if (--s_active == 0)
            {
                s_busyTicks += now - s_busySince;
            }
        }
    }

    /// <summary>A pipeline cache was created from <paramref name="bytes"/> of initial data, starting at <paramref name="start"/>.</summary>
    public static void Seeded(long start, long bytes)
    {
        long ticks = Stopwatch.GetTimestamp() - start;
        lock (s_lock)
        {
            s_seeds++;
            s_seedBytes += bytes;
            s_seedTicks += ticks;
        }
    }

    /// <summary>A step of a pipeline cache save (size query, data query, write) that started at <paramref name="start"/> ended.</summary>
    public static void SaveStep(long start)
    {
        long ticks = Stopwatch.GetTimestamp() - start;
        lock (s_lock)
        {
            s_saveCalls++;
            s_saveTicks += ticks;
        }
    }

    /// <summary>Pipeline creations so far (failed ones included), over all devices.</summary>
    public static int Created
    {
        get
        {
            lock (s_lock)
            {
                return s_pipelines;
            }
        }
    }

    /// <summary>The totals in one line. "wall" is the time with at least one creation running, "summed" adds the threads' times.</summary>
    public static string Describe()
    {
        lock (s_lock)
        {
            return FormattableString.Invariant($"{s_pipelines} created in {Seconds(s_busyTicks):F1} s wall, {Seconds(s_summedTicks):F1} s summed, longest {Seconds(s_longestTicks):F1} s ({s_longest}); {s_seeds} cache seeds of {s_seedBytes / 1e6:F0} MB in {Seconds(s_seedTicks):F1} s; {s_saveCalls} save steps in {Seconds(s_saveTicks):F1} s");
        }
    }

    private static double Seconds(long ticks) => (double)ticks / Stopwatch.Frequency;
}
