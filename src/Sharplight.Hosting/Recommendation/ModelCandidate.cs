namespace Sharplight.Hosting.Recommendation;

/// <summary>
/// A model a <see cref="ModelRecommender"/> may pick, described by metadata only (no file is read): what it is, what it downloads and what
/// memory it needs on its device. Candidates qualify for a role by <see cref="Kind"/> and <see cref="Tasks"/>, never by id.
/// </summary>
/// <param name="Id">A unique id (also what <see cref="Dependencies"/> name).</param>
/// <param name="Kind">The model kind roles select on, e.g. <c>text-generation</c>, <c>speech-recognition</c>, <c>embeddings</c>.</param>
public sealed record ModelCandidate(string Id, string Kind)
{
    /// <summary>The tasks the model offers, e.g. <c>chat</c>, <c>embedding</c>.</summary>
    public IReadOnlyList<string> Tasks { get; init; } = [];

    /// <summary>The model family (ranked by <see cref="RecommendationRole.Prefer"/>), e.g. <c>Qwen3</c>.</summary>
    public string? Family { get; init; }

    /// <summary>A display name (ranked by <see cref="RecommendationRole.Prefer"/>).</summary>
    public string? Name { get; init; }

    /// <summary>The architecture (ranked by <see cref="RecommendationRole.Prefer"/>).</summary>
    public string? Architecture { get; init; }

    /// <summary>Bytes to download for this model alone (its <see cref="Dependencies"/> count on their own).</summary>
    public long DownloadBytes { get; init; }

    /// <summary>The memory the model needs on its device for one sequence; 0 uses <see cref="DownloadBytes"/>.</summary>
    public long MemoryBytes { get; init; }

    /// <summary>
    /// <see cref="MemoryBytes"/> already contains the context (KV cache) of one sequence; otherwise roles with
    /// <see cref="RecommendationRole.ContextHeadroom"/> add headroom for it.
    /// </summary>
    public bool MemoryIncludesContext { get; init; }

    /// <summary>Ids of candidates that must be downloaded with this one (counted once across the recommended models).</summary>
    public IReadOnlyList<string> Dependencies { get; init; } = [];

    /// <summary>
    /// The model may be recommended. False keeps it in the list only as a dependency of others (e.g. a package this version cannot run on its
    /// own, or one that was withdrawn).
    /// </summary>
    public bool CanRecommend { get; init; } = true;

    /// <summary>The memory the model needs on its device: <see cref="MemoryBytes"/>, else <see cref="DownloadBytes"/>.</summary>
    public long DeviceBytes => MemoryBytes > 0 ? MemoryBytes : DownloadBytes;
}
