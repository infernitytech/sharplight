namespace Sharplight.ModelFeed;

/// <summary>
/// Informal hints for users (<c>ratings</c> in manifests, catalog pages and the model listing, docs/model-feed.md "Ratings"): how capable a
/// model is and how fast it feels. Rough editorial values, not measurements; hosts show them as hints and must not gate anything on them.
/// </summary>
public sealed record PackageRatings
{
    /// <summary>
    /// Quality score, open ended (≥ 0, higher is better, no upper bound): later models simply score higher. Anchored loosely so that
    /// <see cref="QualityAnchor"/> (100) is the best open-weight models of their kind at the end of 2026; compare scores within one
    /// model kind only. <see langword="null"/> when not rated.
    /// </summary>
    public double? Quality { get; init; }

    /// <summary>Speed on hardware the package fits comfortably, closed scale <see cref="PackageSpeedRatings.Min"/>..<see cref="PackageSpeedRatings.Max"/> (5 = fastest), or <see langword="null"/> when not rated.</summary>
    public int? Speed { get; init; }

    /// <summary>One sentence explaining the ratings, or <see langword="null"/>.</summary>
    public string? Note { get; init; }

    /// <summary>The quality score of the best open-weight models of a kind at the end of 2026 (the scale's anchor, not its maximum).</summary>
    public const double QualityAnchor = 100;

    /// <summary>Whether no rating is set.</summary>
    public bool IsEmpty => Quality is null && Speed is null && Note is null;

    /// <summary>These ratings with the unset fields taken from <paramref name="fallback"/>.</summary>
    /// <param name="fallback">Defaults (a model's ratings for one of its variants), or <see langword="null"/>.</param>
    /// <returns>The merged ratings.</returns>
    public PackageRatings Over(PackageRatings? fallback) => fallback is null ? this : new PackageRatings
    {
        Quality = Quality ?? fallback.Quality,
        Speed = Speed ?? fallback.Speed,
        Note = Note ?? fallback.Note,
    };

    /// <summary>The problem with these ratings (quality negative or not finite, speed outside the scale), or <see langword="null"/> when valid.</summary>
    /// <returns>The error message, or <see langword="null"/>.</returns>
    public string? Validate()
    {
        if (Quality is { } quality && (!double.IsFinite(quality) || quality < 0))
        {
            return $"quality rating {quality} must be a finite number ≥ 0";
        }

        if (Speed is { } speed && (speed < PackageSpeedRatings.Min || speed > PackageSpeedRatings.Max))
        {
            return $"speed rating {speed} is outside {PackageSpeedRatings.Min}..{PackageSpeedRatings.Max}";
        }

        return null;
    }
}
