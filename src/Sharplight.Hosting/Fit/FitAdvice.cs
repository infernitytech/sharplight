namespace Sharplight.Hosting.Fit;

/// <summary>Readings of a <see cref="FitReport"/> for people: whether an offload moves only routed experts, and what experts on disk cost.</summary>
public static class FitAdvice
{
    /// <summary>
    /// The read speed assumed for experts on disk (a fast NVMe drive, about 3 GB/s): the engine measures the drive only once the model is
    /// loaded (<c>ExpertStore.MeasuredReadBytesPerSecond</c>).
    /// </summary>
    public const double AssumedDiskBytesPerSecond = 3e9;

    /// <summary>
    /// The offload of <paramref name="report"/> moves only routed experts: what goes to the CPU is no more than the experts' weights (the engine
    /// offloads experts first and keeps attention and the shared layers on the GPU).
    /// </summary>
    /// <param name="report">A plan with <see cref="FitVerdict.NeedsOffload"/>.</param>
    /// <param name="expertBytes">The routed experts' bytes, 0 for a dense model.</param>
    /// <returns>Only experts are offloaded.</returns>
    public static bool IsExpertOffload(FitReport report, long expertBytes)
    {
        ArgumentNullException.ThrowIfNull(report);
        return expertBytes > 0 && report.Verdict == FitVerdict.NeedsOffload && report.SystemMemory is { } system && system.NeededBytes <= expertBytes;
    }

    /// <summary>The bytes of routed experts a plan leaves on disk: what goes to the CPU beyond the system memory available.</summary>
    /// <param name="report">A plan with <see cref="FitReport.ExpertsFromDisk"/>.</param>
    /// <returns>The bytes, 0 when nothing stays on disk.</returns>
    public static long DiskBytes(FitReport report)
    {
        ArgumentNullException.ThrowIfNull(report);
        return report.ExpertsFromDisk && report.SystemMemory is { } system ? Math.Max(0, system.NeededBytes - system.AvailableBytes) : 0;
    }

    /// <summary>
    /// A rough decode speed with experts on disk, in tokens per second: the drive's read speed over the bytes a token reads from disk (the
    /// experts-per-token share of the experts left there, every read a cache miss), so a lower bound; null when nothing is on disk or the share is unknown.
    /// </summary>
    /// <param name="report">The plan.</param>
    /// <param name="activeShare">Experts per token / experts.</param>
    /// <param name="bytesPerSecond">The drive's read speed.</param>
    /// <returns>Tokens per second, or null.</returns>
    public static double? DiskTokensPerSecond(FitReport report, double activeShare, double bytesPerSecond = AssumedDiskBytesPerSecond)
    {
        long disk = DiskBytes(report);
        double perToken = disk * activeShare;
        return disk <= 0 || activeShare <= 0 || perToken <= 0 ? null : bytesPerSecond / perToken;
    }
}
