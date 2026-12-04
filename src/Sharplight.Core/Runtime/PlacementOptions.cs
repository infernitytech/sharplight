namespace Sharplight.Runtime;

/// <summary>How a graph is distributed over devices and compiled.</summary>
public sealed record PlacementOptions
{
    /// <summary>Devices in pipeline order (first device runs the first layers).</summary>
    public required IReadOnlyList<DeviceSlot> Devices { get; init; }
    /// <summary>Fallback device for unsupported ops and layers that do not fit (CPU offload). Optional.</summary>
    public DeviceSlot? Fallback { get; init; }
    /// <summary>Bytes reserved on every device for activations, scratch and driver overhead (default <see cref="DefaultDeviceReserveBytes"/>).</summary>
    public long DeviceReserveBytes { get; init; } = DefaultDeviceReserveBytes;

    /// <summary>The device reserve when neither the load nor the devices (<see cref="DeviceInfo.PlacementReserveBytes"/>) set one: 1 GiB.</summary>
    public const long DefaultDeviceReserveBytes = 1L << 30;

    /// <summary>
    /// The device reserve of a load on <paramref name="devices"/> that sets none: the largest <see cref="DeviceInfo.PlacementReserveBytes"/> of
    /// the devices when every one reports it, else <see cref="DefaultDeviceReserveBytes"/>. One reserve applies to every device of a placement,
    /// so a device without an estimate keeps the 1 GiB for all.
    /// </summary>
    /// <param name="devices">The placement's devices.</param>
    public static long DefaultReserveFor(IEnumerable<DeviceSlot> devices)
    {
        ArgumentNullException.ThrowIfNull(devices);
        long largest = 0;
        foreach (var slot in devices)
        {
            long reported = slot.Device.Info.PlacementReserveBytes;
            if (reported <= 0)
            {
                return DefaultDeviceReserveBytes;
            }

            largest = Math.Max(largest, reported);
        }

        return largest > 0 ? largest : DefaultDeviceReserveBytes;
    }
    /// <summary>
    /// Bytes reserved on a device for every extra device segment that moving groups to the <see cref="Fallback"/> creates (routed experts with
    /// <see cref="SplitExperts"/>, their streamed or sparse compilations, whole layers): a compiled segment's streams, launch recordings and
    /// graphs, and library workspace (its input and output buffers are counted apart). Null (the default): the largest
    /// <see cref="IComputeDevice.SegmentOverheadBytes"/> of the devices, or <see cref="DefaultSegmentReserveBytes"/> when none estimates it.
    /// Loads take <see cref="Tasks.TaskLoadOptions.SegmentReserveBytes"/>; <see cref="CompiledModel.Compile"/> applies the feature toggle
    /// <c>SHARPLIGHT_SEGMENT_RESERVE_MIB</c> (MiB) over it.
    /// </summary>
    public long? SegmentReserveBytes { get; init; }

    /// <summary>The reserve per device segment when <see cref="SegmentReserveBytes"/> is not set and no device estimates its overhead: 8 MiB.</summary>
    public const long DefaultSegmentReserveBytes = 8L << 20;

    /// <summary>The bytes kept free per extra device segment: <see cref="SegmentReserveBytes"/>, or the devices' estimate.</summary>
    internal long SegmentReserve => SegmentReserveBytes
        ?? (Devices.Select(d => d.Device.SegmentOverheadBytes).DefaultIfEmpty(0).Max() is > 0 and var estimate ? estimate : DefaultSegmentReserveBytes);
    /// <summary>Bounds and feature switches used to compile every segment.</summary>
    public required CompileOptions Compile { get; init; }
    /// <summary>
    /// Whether nodes are ordered by data-dependent count level, so that the independent counts a device computes (e.g. the
    /// per-class NonZero and NonMaxSuppression of a detection head) share one segment and one round trip to the host instead of
    /// ending a segment each. Default true; <c>SHARPLIGHT_COUNT_LEVELS=0</c> also turns it off.
    /// </summary>
    public bool GroupDataDependentCounts { get; init; } = true;
    /// <summary>
    /// With a <see cref="Fallback"/> device, whether the routed experts of mixture-of-experts layers are placed apart from the rest of their
    /// layer: when the model does not fit, the routed experts of the first layers go to the fallback (as llama.cpp's <c>--n-cpu-moe</c>), and
    /// attention, shared experts, dense layers and the output head stay on the devices. Default true (whole layers go to the fallback when
    /// false). Loads take <see cref="Tasks.ExpertOptions.SplitFromLayers"/>; <see cref="CompiledModel.Compile"/> applies the feature toggle
    /// <c>SHARPLIGHT_SPLIT_EXPERTS=0|1</c> over it.
    /// </summary>
    public bool SplitExperts { get; init; } = true;
    /// <summary>
    /// With routed experts on a CPU <see cref="Fallback"/>: whether the passes that split a layer's experts between the CPU and the GPU (decode,
    /// up to <c>SHARPLIGHT_SPARSE_EXPERT_ROWS</c> rows) give the GPU a fixed half of each row's slots instead of the share the measured pass
    /// times choose, so their results do not depend on the timing (the devices round their products differently). Default false. Loads take
    /// <see cref="Tasks.ExpertOptions.ReproducibleDecode"/>; <c>SHARPLIGHT_SPARSE_GPU_SLOTS</c> fixes the share for the whole process.
    /// </summary>
    public bool ReproducibleSplitDecode { get; init; }
    /// <summary>
    /// With <see cref="SplitExperts"/> and a CPU fallback: from this many rows per forward pass (prefill) the routed experts that the
    /// placement put on the CPU run on the GPU before them instead, their weights copied in for each pass
    /// (<see cref="CompileOptions.StreamWeights"/>; the GPU keeps room for one layer's experts). 0 turns streaming off. Default 32.
    /// </summary>
    public int StreamExpertsMinRows { get; init; } = 32;
    /// <summary>
    /// Memories for streamed experts the GPU keeps, 1 or 2 (default 1): with two, alternate layers use
    /// alternate memories and the copy of a layer starts while the layer streamed before it still runs, which hides more of the copies
    /// behind prefill work for one more layer's worth of GPU memory (one more expert layer on the CPU in decode).
    /// </summary>
    public int StreamBuffers { get; init; } = 1;

    /// <summary>A copy with the compile options <paramref name="compile"/> and every other setting kept.</summary>
    internal PlacementOptions WithCompile(CompileOptions compile) => this with { Compile = compile };

    /// <summary>A copy that reserves <paramref name="deviceReserveBytes"/> bytes on every device, every other setting kept.</summary>
    internal PlacementOptions WithReserve(long deviceReserveBytes) => this with { DeviceReserveBytes = deviceReserveBytes };

    /// <summary>
    /// These options with the process-wide overrides applied (<see cref="ProcessOverrides"/>: matrix precision, reserve per segment, split
    /// experts), or these options when no override is set.
    /// </summary>
    internal PlacementOptions WithProcessOverrides()
    {
        var precision = ProcessOverrides.MatrixPrecision;
        var segmentReserve = ProcessOverrides.SegmentReserveBytes;
        var splitExperts = ProcessOverrides.SplitExperts;
        if (precision is null && segmentReserve is null && splitExperts is null)
        {
            return this;
        }

        return this with
        {
            Compile = precision is { } p && p != Compile.MatrixPrecision ? Compile with { MatrixPrecision = p } : Compile,
            SegmentReserveBytes = segmentReserve ?? SegmentReserveBytes,
            SplitExperts = splitExperts ?? SplitExperts,
        };
    }
}
