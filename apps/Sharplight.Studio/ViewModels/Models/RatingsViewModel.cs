using System.Globalization;
using Sharplight.ModelFeed;

namespace Sharplight.Studio.ViewModels.Models;

/// <summary>
/// How the feed's informal ratings of a package read (docs/model-feed.md "Ratings"): the open-ended quality score as a plain number, the speed on the
/// closed 1-5 scale as a meter with its label. Values outside the scales count as not rated. Hints only: nothing is gated on them.
/// </summary>
internal sealed class RatingsViewModel
{
    private readonly PackageRatings? _ratings;

    public RatingsViewModel(PackageRatings? ratings) => _ratings = ratings is { IsEmpty: false } ? ratings : null;

    /// <summary>Ratings of a package that has none.</summary>
    public static RatingsViewModel None { get; } = new(null);

    /// <summary>The open-ended quality score (100 = the best open models of their kind at the end of 2026), or null.</summary>
    public double? QualityScore => _ratings?.Quality;

    /// <summary>The package has a quality score.</summary>
    public bool HasQualityScore => QualityScore is not null;

    /// <summary>The quality score as a plain number, e.g. <c>87</c> or <c>112.5</c> (no stars: the scale has no top), or empty.</summary>
    public string QualityScoreText => QualityScore is { } quality ? quality.ToString("0.#", CultureInfo.InvariantCulture) : "";

    /// <summary>The speed rating on the closed 1-5 scale (5 = fastest), or null.</summary>
    public int? Speed => _ratings?.Speed is { } speed && PackageSpeedRatings.Label(speed) is not null ? speed : null;

    /// <summary>The package has a speed rating.</summary>
    public bool HasSpeed => Speed is not null;

    /// <summary>The speed as a five-segment meter, e.g. <c>●●●●○</c>, or empty.</summary>
    public string SpeedMeter => Speed is { } speed ? new string('●', speed) + new string('○', PackageSpeedRatings.Max - speed) : "";

    /// <summary>The speed's label, e.g. <c>fast</c>, or empty.</summary>
    public string SpeedText => Speed is { } speed ? PackageSpeedRatings.Label(speed)! : "";

    /// <summary>A quality score or a speed rating is shown (the badge).</summary>
    public bool HasScores => HasQualityScore || HasSpeed;

    /// <summary>The feed rates the package (scores or only a note; the details' section).</summary>
    public bool HasRatings => _ratings is not null;

    /// <summary>The feed's note on the ratings, or empty.</summary>
    public string Note => _ratings?.Note ?? "";

    /// <summary>The ratings in one line, e.g. <c>Quality 87 · Speed 4/5 (fast)</c>, or empty.</summary>
    public string Text => string.Join(" · ", new[]
    {
        HasQualityScore ? $"Quality {QualityScoreText}" : null,
        Speed is { } speed ? $"Speed {speed}/{PackageSpeedRatings.Max} ({SpeedText})" : null,
    }.Where(part => part is not null));

    /// <summary>The tooltip: the feed's note, then what the numbers mean; empty without ratings.</summary>
    public string ToolTip => !HasRatings ? "" : string.Join("\n", new[]
    {
        _ratings?.Note,
        HasQualityScore ? $"Quality is an informal, open-ended score: {PackageRatings.QualityAnchor:0} is the best open models of their kind at the end of 2026, newer models score higher. Compare it within one task only." : null,
        HasSpeed ? $"Speed {Speed}/{PackageSpeedRatings.Max} is a rough hint of how fast it feels on hardware it fits comfortably." : null,
    }.Where(part => !string.IsNullOrEmpty(part)));
}
