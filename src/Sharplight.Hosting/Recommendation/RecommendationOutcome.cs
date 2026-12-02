namespace Sharplight.Hosting.Recommendation;

/// <summary>What a recommendation found.</summary>
public enum RecommendationOutcome
{
    /// <summary>At least the first role is filled.</summary>
    Recommended,

    /// <summary>No candidate can be recommended at all (empty list, nothing <see cref="ModelCandidate.CanRecommend"/>).</summary>
    NoCandidates,

    /// <summary>There are candidates, but none of the first role fits the memory or the disk of this machine.</summary>
    NothingFits,
}
