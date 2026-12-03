namespace Sharplight.Studio.Models;

/// <summary>A device models can be loaded on, as offered in the load options.</summary>
/// <param name="Id"><c>provider:index</c>, e.g. <c>vulkan:0</c>, or <see cref="AllGpusId"/>.</param>
/// <param name="Name">Device name.</param>
/// <param name="Provider">Execution provider name.</param>
/// <param name="IsGpu">A GPU (else the CPU).</param>
/// <param name="TotalMemory">Device memory in bytes (system memory for the CPU).</param>
/// <param name="Features">Detected device features (provider-neutral names).</param>
/// <param name="GpuKey">Identity of the physical GPU (the same for the entries several providers list for it), or null (the CPU, the split choice).</param>
/// <param name="Variant">The provider's title (<c>Vulkan</c>, <c>CUDA</c>) when the GPU is listed by more than one provider, else null.</param>
/// <param name="IsUnified">The GPU shares system memory (integrated or software GPUs): its memory and the system memory are one pool.</param>
/// <param name="SplitIds">The ids of the GPUs the split choice (<see cref="AllGpusId"/>) puts layers on, in pipeline order; null for every other device.</param>
/// <param name="PlacementReserveBytes">
/// The memory the provider estimates it should keep free on the device (<see cref="Sharplight.Runtime.DeviceInfo.PlacementReserveBytes"/>, 512 MiB on
/// unified-memory Metal), 0 when it reports none (<see cref="ResidencySettings.ReserveFor"/>).
/// </param>
internal sealed record ComputeDeviceOption(string Id, string Name, string Provider, bool IsGpu, long TotalMemory, IReadOnlyList<string> Features,
    string? GpuKey = null, string? Variant = null, bool IsUnified = false, IReadOnlyList<string>? SplitIds = null, long PlacementReserveBytes = 0)
{
    /// <summary>The id of the choice that splits a model's layers over every GPU.</summary>
    public const string AllGpusId = "gpu:all";

    /// <summary>Name and memory for pickers.</summary>
    public string Display => Variant is null ? $"{Name} · {ByteFormat.Format(TotalMemory)}" : $"{Name} ({Variant}) · {ByteFormat.Format(TotalMemory)}";

    /// <summary>The choice that splits a model over every GPU (<see cref="AllGpusId"/>).</summary>
    public bool IsSplit => Id == AllGpusId;

    /// <summary>
    /// The GPUs a model is split over: with a discrete GPU present, the integrated (unified-memory) GPUs are left out — their memory is
    /// system memory, and the split's free-memory weights would put a large share of the layers on them. They stay selectable on their own.
    /// </summary>
    /// <param name="gpus">The GPU entries (one per physical GPU).</param>
    public static List<ComputeDeviceOption> SplitCandidates(IEnumerable<ComputeDeviceOption> gpus)
    {
        var list = gpus.Where(gpu => gpu.IsGpu && !gpu.IsSplit).ToList();
        return list.Any(gpu => !gpu.IsUnified) ? [.. list.Where(gpu => !gpu.IsUnified)] : list;
    }

    /// <summary>The choice that splits a model over <paramref name="gpus"/>: their memory added up, the features they all have.</summary>
    /// <param name="gpus">The GPUs (at least two).</param>
    public static ComputeDeviceOption AllGpus(IReadOnlyList<ComputeDeviceOption> gpus)
    {
        IEnumerable<string> features = gpus.Count == 0 ? [] : gpus[0].Features;
        foreach (var gpu in gpus.Skip(1))
        {
            features = features.Intersect(gpu.Features, StringComparer.Ordinal);
        }

        return new ComputeDeviceOption(AllGpusId, $"All GPUs ({gpus.Count}, split)", "", true, gpus.Sum(gpu => gpu.TotalMemory), [.. features],
            SplitIds: [.. gpus.Select(gpu => gpu.Id)]);
    }
}
