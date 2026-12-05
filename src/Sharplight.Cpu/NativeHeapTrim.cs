using System.Runtime.InteropServices;

namespace Sharplight.Cpu;

/// <summary>
/// Hands memory the CPU provider freed back to the operating system on glibc Linux (#1632). The provider's buffers come from
/// <c>malloc</c> (<see cref="Mem"/>, <see cref="CpuSharedArena"/>), and glibc keeps freed blocks below its mmap threshold (which grows
/// to 32 MB after the first large free) in its per-thread arenas instead of unmapping them. A process that loads and disposes
/// models one after another therefore keeps growing: the AudioModels suite's MusicGen tests held 23.6 GB of anonymous memory in their
/// 24 GB scope, 9.3 GB of it freed blocks, and were OOM-killed; the retained bytes also count as cgroup usage, so
/// <see cref="CpuDevice.AvailableMemory"/> reports them as taken and later loads fail with "has no room". <c>malloc_trim(0)</c> returns
/// the free pages of every arena (7.6 to 2.9 GB after a disposed MusicGen model).
/// <para>
/// Disposed segments report their bytes (<see cref="Released"/>); from <see cref="ThresholdBytes"/> on, one trim runs on the thread
/// pool, and <see cref="CpuDevice.AvailableMemory"/> trims synchronously before it measures (<see cref="TrimPending"/>). Elsewhere
/// (macOS, Windows, musl, Android) this does nothing. <c>SHARPLIGHT_CPU_HEAP_TRIM=0</c> turns it off.
/// </para>
/// </summary>
internal static unsafe class NativeHeapTrim
{
    /// <summary>Released bytes from which a trim runs (64 MiB: below that, the trim's walk over every arena is not worth it).</summary>
    public const long ThresholdBytes = 64L << 20;

    private static readonly delegate* unmanaged<nuint, int> s_trim = Resolve();
    private static long s_pending;
    private static int s_running;
    private static int s_queued;
    private static long s_trims;

    /// <summary>Whether trims run in this process (glibc's <c>malloc_trim</c> was found and the toggle does not turn them off).</summary>
    public static bool Enabled => s_trim != null;

    /// <summary>The bytes released since the last trim (tests).</summary>
    public static long PendingBytes => Interlocked.Read(ref s_pending);

    /// <summary>The number of trims run so far (tests).</summary>
    public static long Trims => Interlocked.Read(ref s_trims);

    /// <summary>Records <paramref name="bytes"/> freed; queues one trim on the thread pool once the released bytes reach the threshold.</summary>
    public static void Released(long bytes)
    {
        if (s_trim == null || bytes <= 0)
        {
            return;
        }

        if (Interlocked.Add(ref s_pending, bytes) >= ThresholdBytes && Interlocked.CompareExchange(ref s_queued, 1, 0) == 0)
        {
            ThreadPool.UnsafeQueueUserWorkItem(static _ =>
            {
                Volatile.Write(ref s_queued, 0);
                TrimPending();
            }, null);
        }
    }

    /// <summary>Trims now when at least <see cref="ThresholdBytes"/> were released since the last trim; true when it trimmed.</summary>
    public static bool TrimPending()
    {
        if (s_trim == null || Interlocked.Read(ref s_pending) < ThresholdBytes || Interlocked.CompareExchange(ref s_running, 1, 0) != 0)
        {
            return false;
        }

        try
        {
            Interlocked.Exchange(ref s_pending, 0);
            s_trim(0);
            Interlocked.Increment(ref s_trims);
            return true;
        }
        finally
        {
            Volatile.Write(ref s_running, 0);
        }
    }

    private static delegate* unmanaged<nuint, int> Resolve()
    {
        if (!OperatingSystem.IsLinux() || OperatingSystem.IsAndroid() || DiagnosticSwitches.NoHeapTrim)
        {
            return null;
        }

        // glibc only: musl and bionic have no malloc_trim (their free returns memory on its own terms).
        if (!NativeLibrary.TryLoad("libc.so.6", out nint libc) || !NativeLibrary.TryGetExport(libc, "malloc_trim", out nint trim))
        {
            return null;
        }

        return (delegate* unmanaged<nuint, int>)trim;
    }
}
