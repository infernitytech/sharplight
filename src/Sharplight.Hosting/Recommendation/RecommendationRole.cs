namespace Sharplight.Hosting.Recommendation;

/// <summary>How one role of a recommendation is filled: which candidates qualify and which families come first.</summary>
public sealed record RecommendationRole
{
    /// <summary>The role's name, e.g. <c>chat</c>, <c>speech</c>, <c>embedding</c> (returned in <see cref="RecommendedModel.Role"/>).</summary>
    public string Name { get; init; } = "";

    /// <summary>The <see cref="ModelCandidate.Kind"/> a candidate must have (case-insensitive).</summary>
    public string Kind { get; init; } = "";

    /// <summary>A task the candidate must list (case-insensitive), or null for any.</summary>
    public string? Task { get; init; }

    /// <summary>
    /// Text fragments ranked best first. A candidate ranks by the first fragment found in its family, name, architecture or id (case-insensitive);
    /// candidates that match none rank last. Within a rank the largest candidate that fits comes first.
    /// </summary>
    public IReadOnlyList<string> Prefer { get; init; } = [];

    /// <summary>The role's model is ticked by default (the first role's model always is).</summary>
    public bool Preselected { get; init; }

    /// <summary>
    /// Candidates whose download (with required dependencies) is larger are not offered, in MiB; 0 for no limit (the first role then uses
    /// <see cref="RecommendationPreferences.MaxDownloadMiB"/>).
    /// </summary>
    public long MaxDownloadMiB { get; init; }

    /// <summary>
    /// The role's models keep a KV cache: a candidate whose memory figure has no context part (<see cref="ModelCandidate.MemoryIncludesContext"/>)
    /// gets headroom for <see cref="RecommendationPreferences.ContextTokens"/> on top (text generation).
    /// </summary>
    public bool ContextHeadroom { get; init; }
}
