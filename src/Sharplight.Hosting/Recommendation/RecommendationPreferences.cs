namespace Sharplight.Hosting.Recommendation;

/// <summary>The knobs of a <see cref="ModelRecommender"/>. The defaults suit a desktop that also runs other applications.</summary>
public sealed record RecommendationPreferences
{
    /// <summary>The connection speed the download time estimate assumes, in megabits per second.</summary>
    public double AssumedDownloadMbps { get; init; } = 100;

    /// <summary>The share of a GPU's free memory a model with its context may need (the rest is left to the driver and the desktop).</summary>
    public double GpuMemoryFraction { get; init; } = 0.9;

    /// <summary>The share of system memory a model may need when it runs on the CPU.</summary>
    public double CpuMemoryFraction { get; init; } = 0.4;

    /// <summary>The most memory a CPU model may need, in MiB.</summary>
    public long CpuMaxMiB { get; init; } = 3072;

    /// <summary>The context length a model of a <see cref="RecommendationRole.ContextHeadroom"/> role must have room for next to its weights, in tokens.</summary>
    public int ContextTokens { get; init; } = 4096;

    /// <summary>KV cache headroom added when the candidate gives no context figure, as a share of its memory.</summary>
    public double KvHeadroomFraction { get; init; } = 0.12;

    /// <summary>The least KV cache headroom added, in MiB.</summary>
    public long KvHeadroomMinMiB { get; init; } = 256;

    /// <summary>The first role's models whose download is larger are not recommended, in MiB (0 for no limit).</summary>
    public long MaxDownloadMiB { get; init; } = 20480;

    /// <summary>Disk space that stays free after the downloads, in MiB.</summary>
    public long DiskReserveMiB { get; init; } = 2048;

    /// <summary>
    /// The roles, in the order they are filled. The first is the primary one: it is sized to the machine and must be filled, or nothing is
    /// recommended; the others share what memory it left.
    /// </summary>
    public IReadOnlyList<RecommendationRole> Roles { get; init; } = [];
}
