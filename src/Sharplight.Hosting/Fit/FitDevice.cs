namespace Sharplight.Hosting.Fit;

/// <summary>A device a model can be loaded on, as <see cref="FitSuggestions"/> sees it (provider-neutral).</summary>
/// <param name="Id">The device id (<c>provider:index</c>, matching a <see cref="DeviceMemory.Id"/>), or the id of a split choice.</param>
/// <param name="IsGpu">A GPU (or a split over GPUs); else the CPU.</param>
/// <param name="IsSplit">The choice that splits a model's layers over several GPUs.</param>
/// <param name="IsUnified">The GPU shares system memory (integrated or software GPUs).</param>
/// <param name="SplitIds">With <paramref name="IsSplit"/>: the ids of the GPUs it puts layers on, in pipeline order; null = every GPU.</param>
public sealed record FitDevice(string Id, bool IsGpu, bool IsSplit = false, bool IsUnified = false, IReadOnlyList<string>? SplitIds = null);
