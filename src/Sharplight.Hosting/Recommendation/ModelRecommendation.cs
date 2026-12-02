namespace Sharplight.Hosting.Recommendation;

/// <summary>The models recommended for a machine, or why there are none.</summary>
public sealed record ModelRecommendation
{
    /// <summary>What was found.</summary>
    public RecommendationOutcome Outcome { get; init; }

    /// <summary>The recommended models, the first role's first; empty unless <see cref="Outcome"/> is <see cref="RecommendationOutcome.Recommended"/>.</summary>
    public IReadOnlyList<RecommendedModel> Models { get; init; } = [];

    /// <summary>The recommendation is sized to the CPU because the machine has no GPU that offers more than the CPU allowance.</summary>
    public bool CpuOnly { get; init; }

    /// <summary>The memory the first role's model may need on this machine.</summary>
    public long MemoryBudgetBytes { get; init; }

    /// <summary>
    /// With <see cref="RecommendationOutcome.NothingFits"/>: a model would fit the memory, but not the free disk space
    /// (<see cref="MachineProfile.FreeDiskBytes"/> less <see cref="RecommendationPreferences.DiskReserveMiB"/>).
    /// </summary>
    public bool DiskTooSmall { get; init; }

    /// <summary>Why the first model was chosen, e.g. <c>Fits in 7.2 GB free of 8.0 GB GPU memory (needs about 5.6 GB), with room for a 4096-token context.</c>; empty without a recommendation.</summary>
    public string Reason { get; init; } = "";

    /// <summary>Explains an empty result; empty otherwise.</summary>
    public string Message { get; init; } = "";
}
