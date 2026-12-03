using Sharplight.Runtime;

namespace Sharplight.Hosting.Fit;

/// <summary>A change to a load's settings with the verdict it leads to (<see cref="FitSuggestions"/>); the host words it.</summary>
/// <param name="Kind">What changes.</param>
/// <param name="Settings">The settings with the change applied.</param>
/// <param name="Verdict">The verdict with the change.</param>
/// <param name="Footprint">The estimated footprint with the change.</param>
/// <param name="Report">The plan with the change; for <see cref="FitChangeKind.CpuOffload"/> the plan as configured (whose CPU share applies).</param>
public sealed record FitChange(FitChangeKind Kind, FitConfiguration Settings, FitVerdict Verdict, ModelFootprint Footprint, FitReport? Report = null);
