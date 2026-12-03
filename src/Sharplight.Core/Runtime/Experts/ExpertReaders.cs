namespace Sharplight.Runtime.Experts;

/// <summary>
/// The expert readers of this platform: on Linux io_uring where the kernel allows it (detected at run time: old kernels and seccomp profiles
/// of containers refuse it), else positional reads on a few threads; elsewhere the threads. <c>SHARPLIGHT_EXPERT_READER</c> (<c>io_uring</c>,
/// <c>threads</c>) picks one; the reads in flight are the depth asked for (<see cref="Tasks.ExpertOptions.ReadDepth"/>, overridden for
/// measurements by <c>SHARPLIGHT_EXPERT_READ_DEPTH</c>), default 32 for io_uring, 8 threads; without one the store widens the reader up to 64
/// where its probe finds a latency per read (<see cref="ExpertReadTuning"/>).
/// <see cref="ReadLimitVariable"/> and <see cref="ReadLatencyVariable"/> (diagnostics) limit the thread reader's bandwidth and add a latency
/// per read to emulate a slower drive (either implies the threads, except that <c>SHARPLIGHT_EXPERT_READER=io_uring</c> emulates both on the
/// ring: completions paced to the bandwidth, a kernel timeout linked ahead of every read for the latency). The ring has room for 64 reads and
/// caps the reads in flight in software, so the store widens it like the threads.
/// </summary>
public static class ExpertReaders
{
    /// <summary>The diagnostic switch that limits reads to a bandwidth in MB/s (10^6 bytes), to measure a slow drive on a fast one.</summary>
    public const string ReadLimitVariable = "SHARPLIGHT_EXPERT_READ_LIMIT_MBPS";

    /// <summary>The diagnostic switch that adds a latency in microseconds to every read (it holds the reading thread).</summary>
    public const string ReadLatencyVariable = "SHARPLIGHT_EXPERT_READ_LATENCY_US";

    private const int DefaultRingDepth = 32;
    private const int DefaultThreads = 8;

    /// <summary>
    /// The reads in flight forced for the process (<c>SHARPLIGHT_EXPERT_READ_DEPTH</c>, a measurement override of
    /// <see cref="Tasks.ExpertOptions.ReadDepth"/>), or null.
    /// </summary>
    internal static int? DepthOverride => int.TryParse(FeatureToggles.Read("SHARPLIGHT_EXPERT_READ_DEPTH"), out int d) && d > 0 ? d : null;

    /// <summary>Creates the reader to use.</summary>
    /// <param name="log">Receives why io_uring is not used, or null.</param>
    /// <param name="depth">
    /// Reads in flight (<see cref="Tasks.ExpertOptions.ReadDepth"/>), or null for the reader's default; <c>SHARPLIGHT_EXPERT_READ_DEPTH</c>
    /// overrides it.
    /// </param>
    /// <param name="kind">
    /// The reader to use (<see cref="Tasks.ExpertOptions.Reader"/>), or null for <see cref="ExpertReaderKind.Auto"/>; <c>SHARPLIGHT_EXPERT_READER</c>
    /// overrides it.
    /// </param>
    public static IExpertReader CreateDefault(Action<string>? log = null, int? depth = null, ExpertReaderKind? kind = null)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(depth ?? 1, 1, nameof(depth));
        var choice = ProcessOverrides.ExpertReader ?? kind ?? ExpertReaderKind.Auto;
        depth = DepthOverride ?? depth;
        double limit = double.TryParse(FeatureToggles.Read(ReadLimitVariable), System.Globalization.NumberStyles.Float,
            System.Globalization.CultureInfo.InvariantCulture, out double mbps) && mbps > 0 ? mbps * 1e6 : 0;
        double latency = double.TryParse(FeatureToggles.Read(ReadLatencyVariable), System.Globalization.NumberStyles.Float,
            System.Globalization.CultureInfo.InvariantCulture, out double us) && us > 0 ? us * 1e-6 : 0;
        bool emulates = limit > 0 || latency > 0;
        if (choice != ExpertReaderKind.Threads && (!emulates || choice == ExpertReaderKind.IoUring) && OperatingSystem.IsLinux())
        {
            if (IoUringExpertReader.TryCreate(depth ?? DefaultRingDepth, out var ring, out string? reason, latency, limit))
            {
                return ring!;
            }

            log?.Invoke($"Experts on disk: io_uring is unavailable ({reason}); reading with {depth ?? DefaultThreads} threads instead.");
        }

        return new ThreadPoolExpertReader(depth ?? DefaultThreads, limit, latency);
    }

    /// <summary>Creates the io_uring reader, or returns null where io_uring is unavailable.</summary>
    /// <param name="depth">Reads in flight at most (until <see cref="IExpertReader.TryWiden"/>; the ring has room for at least 64).</param>
    /// <param name="reason">Why it is unavailable, or null.</param>
    /// <param name="latencySeconds">An emulated latency per read (a diagnostic, Linux 5.16+), or 0 for none.</param>
    /// <param name="bytesPerSecond">An emulated bandwidth (a diagnostic, Linux 5.11+), or 0 for none.</param>
    public static IExpertReader? TryCreateIoUring(int depth, out string? reason, double latencySeconds = 0, double bytesPerSecond = 0)
        => IoUringExpertReader.TryCreate(depth, out var ring, out reason, latencySeconds, bytesPerSecond) ? ring : null;

    /// <summary>Creates the portable reader: positional reads on <paramref name="threads"/> threads.</summary>
    /// <param name="threads">Reads in flight at most.</param>
    public static IExpertReader CreateThreads(int threads) => new ThreadPoolExpertReader(threads);
}
