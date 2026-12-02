using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Sharplight.Runtime;
namespace Sharplight.Cpu;

/// <summary>
/// Parallel-for with a process-wide degree of parallelism. Loops run on a dedicated spinning thread pool
/// (<see cref="CpuThreadPool"/>); a loop started while the pool is busy (another thread's loop, or a nested loop inside a
/// body) falls back to <see cref="Parallel.For(int, int, ParallelOptions, Action{int})"/>.
/// </summary>
/// <remarks>
/// Diagnostic environment switches: <c>SHARPLIGHT_CPU_THREADS</c> (initial degree of parallelism, default: <see cref="DefaultThreads"/>) and <c>SHARPLIGHT_CPU_SPIN_US</c> (how long idle workers spin before blocking, default 200 µs).
/// </remarks>
internal static class CpuParallel
{
    private const int DefaultSpinMicroseconds = 200;
    private static readonly Lazy<CpuThreadPool> s_pool = new(CreatePool);
    private static int s_threads = InitialThreads();
    private static ParallelOptions s_opts = new() { MaxDegreeOfParallelism = s_threads };
    private static int s_busy;

    /// <summary>Degree of parallelism used by all kernels (process-wide).</summary>
    public static int Threads
    {
        get => s_threads;
        set
        {
            s_threads = Math.Max(1, value);
            s_opts = new ParallelOptions { MaxDegreeOfParallelism = s_threads };
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void For(int n, Action<int> body) => For(n, body, 1);

    /// <summary>
    /// <see cref="For(int, Action{int})"/> with the items split into one contiguous range per last-level cache when
    /// <paramref name="caches"/> &gt; 1 (<see cref="CpuTopology.LastLevelCaches"/>): the threads of one CCD work through their
    /// CCD's range together (see <see cref="CpuThreadJob"/>).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void For(int n, Action<int> body, int caches)
    {
        if (n <= 0)
        {
            return;
        }

        int threads = Threads;
        if (n == 1 || threads == 1)
        {
            for (int i = 0; i < n; i++)
            {
                body(i);
            }
            return;
        }

        if (Interlocked.CompareExchange(ref s_busy, 1, 0) == 0)
        {
            try
            {
                s_pool.Value.Run(n, Math.Min(n, threads) - 1, body, caches);
            }
            finally
            {
                Volatile.Write(ref s_busy, 0);
            }

            return;
        }

        Parallel.For(0, n, s_opts, body);
    }

    /// <summary>Number of chunks for <paramref name="total"/> work items of which each chunk should have at least <paramref name="minChunk"/>.</summary>
    public static int Chunks(long total, long minChunk)
    {
        if (total <= minChunk)
        {
            return 1;
        }

        long c = Math.Min(Threads * 4L, total / minChunk);
        return (int)Math.Max(1, c);
    }

    private static int InitialThreads() =>
        int.TryParse(FeatureToggles.Read("SHARPLIGHT_CPU_THREADS"), out var t) && t > 0 ? t : DefaultThreads(RuntimeInformation.ProcessArchitecture, Environment.ProcessorCount, CpuTopology.PerformanceCpus);

    /// <summary>
    /// The degree of parallelism without <c>SHARPLIGHT_CPU_THREADS</c> or <see cref="DeviceOptions.Threads"/>: the logical processors, except
    /// on an Arm64 big.LITTLE processor (phones, Linux / Android, #32), where it is the number of performance cores: a loop split evenly over
    /// all cores waits for its slices on the little cores, which run at a third of a big core's speed or less. x86 hybrids keep every core
    /// (unmeasured).
    /// </summary>
    internal static int DefaultThreads(Architecture architecture, int processors, int[]? performanceCpus) =>
        architecture == Architecture.Arm64 && performanceCpus is { Length: > 0 } big && big.Length < processors
            ? big.Length
            : Math.Max(1, processors);

    private static CpuThreadPool CreatePool()
    {
        int spin = int.TryParse(FeatureToggles.Read("SHARPLIGHT_CPU_SPIN_US"), out var s) && s >= 0 ? s : DefaultSpinMicroseconds;
        return new CpuThreadPool(Math.Max(Environment.ProcessorCount, s_threads) - 1, spin);
    }
}
