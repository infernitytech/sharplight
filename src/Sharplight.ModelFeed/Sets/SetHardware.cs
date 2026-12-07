namespace Sharplight.ModelFeed.Sets;

/// <summary>What a host can give a model set (<see cref="FeedSetSelector"/>): a machine, or the nodes of a cluster added up.</summary>
public sealed record SetHardware
{
    /// <summary>GPU memory available for models, all GPUs together (0 without a usable GPU).</summary>
    public long GpuMemoryBytes { get; init; }

    /// <summary>GPU memory available on the largest single GPU (each model is placed on one GPU).</summary>
    public long LargestGpuMemoryBytes { get; init; }

    /// <summary>System memory available for models on the CPU.</summary>
    public long SystemMemoryBytes { get; init; }

    /// <summary>Free disk space where packages are stored, or <see langword="null"/> when unknown (not checked).</summary>
    public long? FreeDiskBytes { get; init; }

    /// <summary>Packages already installed: they need no download (their memory still counts).</summary>
    public IReadOnlySet<string> Installed { get; init; } = new HashSet<string>(StringComparer.Ordinal);
}
