using Sharplight.Runtime;

namespace Sharplight.Hosting.Fit;

/// <summary>What a <see cref="FitChange"/> changes.</summary>
public enum FitChangeKind
{
    /// <summary>Turn on CPU offload (<see cref="FitChange.Report"/>'s <see cref="FitReport.CpuShare"/> is the share on the CPU).</summary>
    CpuOffload,

    /// <summary>Read a mixture-of-experts model's routed experts from disk (<see cref="FitAdvice.DiskBytes"/> of the report stay there).</summary>
    ExpertsOnDisk,

    /// <summary>A shorter context.</summary>
    ShorterContext,

    /// <summary>A smaller KV cache type.</summary>
    SmallerKvCache,

    /// <summary>One parallel slot instead of several.</summary>
    FewerSlots,

    /// <summary>Split the layers over the GPUs (the split device's members: <see cref="FitSuggestions.SplitMembers"/>).</summary>
    Split,

    /// <summary>A sizing row: the longest context that fits on the chosen device without offloading.</summary>
    LongestContextOnDevice,

    /// <summary>A sizing row: the longest context that fits with CPU offload (<see cref="ContextFit.ExpertOffload"/> tells which offload).</summary>
    LongestContextWithOffload,

    /// <summary>A sizing row: the other KV cache type (Q8_0 against F16) of a model that fits.</summary>
    OtherKvCache,
}

/// <summary>A change to a load's settings with the verdict it leads to (<see cref="FitSuggestions"/>); the host words it.</summary>
/// <param name="Kind">What changes.</param>
/// <param name="Settings">The settings with the change applied.</param>
/// <param name="Verdict">The verdict with the change.</param>
/// <param name="Footprint">The estimated footprint with the change.</param>
/// <param name="Report">The plan with the change; for <see cref="FitChangeKind.CpuOffload"/> the plan as configured (whose CPU share applies).</param>
public sealed record FitChange(FitChangeKind Kind, FitSettings Settings, FitVerdict Verdict, ModelFootprint Footprint, FitReport? Report = null);
