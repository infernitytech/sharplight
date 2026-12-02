namespace Sharplight.Runtime;

/// <summary>Result of placement: which device each group/node goes to and the resulting segments.</summary>
public sealed class PlacementPlan
{
    /// <summary>Devices in use: the pipeline devices in order, followed by the fallback device when one was given.</summary>
    public required IReadOnlyList<DeviceSlot> Slots { get; init; }
    /// <summary>The graph cut into consecutive device-local segments, in execution order.</summary>
    public required IReadOnlyList<GraphSegment> Segments { get; init; }
    /// <summary>Index into <see cref="Slots"/> per placement group (<see cref="Graph.Node.Group"/>).</summary>
    public required IReadOnlyDictionary<string, int> GroupDevice { get; init; }
    /// <summary>Bytes of weights and state assigned to each slot.</summary>
    public required IReadOnlyDictionary<int, long> BytesPerSlot { get; init; }
    /// <summary>
    /// Segments of routed experts on the CPU fallback that a GPU runs instead for large batches, streaming their weights
    /// (<see cref="PlacementOptions.StreamExpertsMinRows"/>): segment index to the slot of that GPU.
    /// </summary>
    public IReadOnlyDictionary<int, int> StreamedSegments { get; init; } = new Dictionary<int, int>();
    /// <summary>
    /// Routed-expert groups on the CPU fallback whose weights stay on disk and are read into the expert cache on demand
    /// (<see cref="CompileOptions.DiskExperts"/>); empty when the experts are resident.
    /// </summary>
    public IReadOnlySet<string> DiskExpertGroups { get; init; } = new HashSet<string>();

    /// <summary>
    /// Per slot whose device uses memory-mapped weights in place (<see cref="IComputeDevice.UsesMappedWeightsInPlace"/>, the CPU): the bytes of
    /// mapped weights beyond the device's available memory. The placement counts mapped weights against the physical memory (they are
    /// file-backed and reclaimable), so a model larger than the available memory still loads, but every decode step then reads those bytes
    /// from the file again. Slots without such bytes are absent.
    /// </summary>
    public IReadOnlyDictionary<int, long> PagedBytesPerSlot { get; init; } = new Dictionary<int, long>();

    /// <summary>
    /// Per pipeline slot that holds copies of its weights: the bytes of the slot's capacity (memory limit or available memory at placement, less
    /// the reserve) the placement left unused beside its weights, state and estimated activations, I/O and segment overhead. When a compilation
    /// runs out of memory, the plan's estimate fell short by this headroom plus what the rest still lacks, which the next placement keeps free
    /// (<see cref="CompiledModel.Compile"/>).
    /// </summary>
    public IReadOnlyDictionary<int, long> HeadroomPerSlot { get; init; } = new Dictionary<int, long>();

    /// <summary>The available memory of each pipeline slot's device when the placement was made (slots of <see cref="HeadroomPerSlot"/>).</summary>
    internal IReadOnlyDictionary<int, long> AvailablePerSlot { get; init; } = new Dictionary<int, long>();

    /// <summary>Multi-line, human-readable summary of the placement.</summary>
    public string Describe()
    {
        var lines = new List<string>();
        for (int s = 0; s < Slots.Count; s++)
        {
            var groups = GroupDevice.Where(kv => kv.Value == s).Select(kv => kv.Key).ToList();
            lines.Add($"slot {s} {Slots[s].Device.Info.Name}: {groups.Count} groups, {BytesPerSlot.GetValueOrDefault(s) / (1024.0 * 1024 * 1024):F2} GiB weights+state");
        }
        foreach (var (s, bytes) in PagedBytesPerSlot)
        {
            lines.Add($"warning: slot {s} {Slots[s].Device.Info.Name}: {bytes / (1024.0 * 1024 * 1024):F2} GiB of memory-mapped weights exceed the available memory; "
                + "decoding pages them in from the file (slow while other processes hold the memory)");
        }

        if (DiskExpertGroups.Count > 0)
        {
            lines.Add($"{DiskExpertGroups.Count} routed-expert group(s) on disk");
        }

        lines.Add($"{Segments.Count} segment(s): " + string.Join(" → ", Segments.Select(sg => $"[{sg.Index}@{sg.DeviceSlot}: {sg.Nodes.Count} nodes]")));
        return string.Join(Environment.NewLine, lines);
    }
}
