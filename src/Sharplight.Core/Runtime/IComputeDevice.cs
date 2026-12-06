using Sharplight.Graph;

namespace Sharplight.Runtime;

/// <summary>An opened device able to compile and run graph segments.</summary>
public interface IComputeDevice : IDisposable
{
    /// <summary>The device this instance runs on.</summary>
    public DeviceInfo Info { get; }
    /// <summary>Features this opened device may use: detected minus <see cref="DeviceOptions.DisabledFeatures"/> (and the environment).</summary>
    public IReadOnlySet<string> EnabledFeatures => DeviceFeatures.Effective(Info.Features);
    /// <summary>
    /// Memory budget remaining for new allocations, the figure placements fill (<see cref="PlacementPlanner"/>, hosting's admission). Normally
    /// <see cref="GetMemoryInfo"/>'s <see cref="DeviceMemoryInfo.Available"/>; a device on memory it shares with the host may report more here
    /// than there (#801): its reported figures take other processes' use off, while a placement shrunk to them would only move work to a CPU
    /// fallback that draws on the same memory.
    /// </summary>
    public long AvailableMemory { get; }
    /// <summary>
    /// Current device memory figures. Devices that can ask the driver (<see cref="DeviceFeatures.MemoryBudget"/>) report
    /// the live budget, which already accounts for other processes; others derive it from <see cref="AvailableMemory"/>.
    /// Cheap enough to call per load decision; safe from any thread.
    /// </summary>
    public DeviceMemoryInfo GetMemoryInfo()
    {
        long total = Info.TotalMemory;
        long avail = AvailableMemory;
        return new DeviceMemoryInfo(total, total, Math.Max(0, total - avail), Math.Max(0, total - avail), false);
    }
    /// <summary>
    /// Whether compilations on this device share weight buffers through <see cref="CompileOptions.SharedWeights"/> (see
    /// <see cref="Runtime.SharedWeights"/> for the provider contract). False (the default): each compiled segment holds its own copy.
    /// </summary>
    public bool SharesWeights => false;

    /// <summary>
    /// Whether compilations on this device use weights from memory-mapped files in place (zero-copy) instead of copying them into device
    /// memory. Such weights are file-backed pages the operating system can reclaim and read again, so <see cref="PlacementPlanner"/> counts
    /// them against <see cref="DeviceInfo.TotalMemory"/> rather than <see cref="AvailableMemory"/> (copies and states still count against the
    /// available memory). False (the default): every weight takes device memory.
    /// </summary>
    public bool UsesMappedWeightsInPlace => false;

    /// <summary>
    /// Whether compilations on this device honour <see cref="CompileOptions.StreamWeights"/> (weights copied in at every execution, the
    /// streamed segments of one graph sharing the memory). False (the default): the device keeps every weight it compiles.
    /// </summary>
    public bool StreamsWeights => false;

    /// <summary>
    /// Whether compilations on this device honour <see cref="CompileOptions.SparseExpertSlots"/> (expert banks holding a few experts, the
    /// selected ones copied in at every execution). False (the default): <see cref="CompiledModel"/> does not split expert passes onto it.
    /// </summary>
    public bool StreamsSelectedExperts => false;

    /// <summary>
    /// Whether the streamed compilations of <see cref="StreamsWeights"/> also take routed experts left on disk (<see cref="CompileOptions.DiskExperts"/>):
    /// before a pass they copy its experts from the expert cache's slots into the whole bank, a chunk of the cache at a time, so large passes
    /// (prefill) of those layers run on the device instead of the CPU. False (the default) keeps them on the CPU.
    /// </summary>
    public bool StreamsFromExpertCache => false;

    /// <summary>
    /// Whether a data-dependent count (<see cref="Graph.ComputeGraph.DynamicSymbols"/>) a node on this device publishes is known only once
    /// its segment has finished (read back with the outputs), so <see cref="PlacementPlanner"/> ends the segment after it. The default
    /// is true for every device that is not a CPU; a CPU device publishes the count as soon as the node has run. Providers whose CPU
    /// implementations still run segments as device submissions (Vulkan on Mesa's llvmpipe reports <see cref="DeviceKind.Cpu"/>)
    /// return true.
    /// </summary>
    public bool PublishesCountsAtSegmentEnd => Info.Kind != DeviceKind.Cpu;

    /// <summary>
    /// Device memory one compiled segment of this device takes beyond the buffers it allocates: driver objects such as its streams and events
    /// and the instantiated graphs of its recorded steps, estimated by the provider. A placement keeps this much free for every device segment
    /// it adds by moving groups to the fallback device (<see cref="PlacementOptions.SegmentReserveBytes"/> when that is not set). Default 0.
    /// </summary>
    public long SegmentOverheadBytes => 0;

    /// <summary>
    /// Whether compilations on this device put the values that cross the segments of one graph into shared memory
    /// (<see cref="CompileOptions.SegmentIo"/>), and how many copies of that memory they hold in device memory (a second one for uploads
    /// through host-visible device memory, for example). 0 (the default): every segment has its own input and output buffers.
    /// </summary>
    public int SharedSegmentIoCopies => 0;

    /// <summary>
    /// The largest weight tensor in bytes the device holds in one buffer (Vulkan without sparse binding: one allocation of at most
    /// <c>maxMemoryAllocationSize</c> or <see cref="DeviceMemoryLimits.MaxAllocation"/>, as on phones; Metal: <c>maxBufferLength</c>).
    /// <see cref="CompiledModel"/> splits larger weights of products, lookups, expert banks and convolutions into row ranges that fit
    /// (#747, #758; see <c>WeightSplitting</c>). <see cref="long.MaxValue"/> (the default): no limit.
    /// </summary>
    public long LargestWeightBuffer => long.MaxValue;

    /// <summary>
    /// Device memory a compilation with <paramref name="options"/> allocates for <paramref name="weight"/>, read by <paramref name="readers"/>
    /// (every node of the graph that reads it as an input): its layout on the device may differ in size from the stored bytes (CUDA's planar
    /// NVFP4_GS repack drops the repeated per-block global scale, ~9 % less, #1269). <see cref="PlacementPlanner"/> fills the device with
    /// these bytes (#1576). Never more than the device allocates; when unsure, the stored size. Default: <see cref="Models.WeightInfo.ByteSize"/>.
    /// </summary>
    /// <param name="weight">The weight.</param>
    /// <param name="readers">The nodes reading it.</param>
    /// <param name="options">The compile options of the placement.</param>
    public long ResidentWeightBytes(Models.WeightInfo weight, IReadOnlyList<Node> readers, CompileOptions options) => weight.ByteSize;

    /// <summary>Whether the device can execute the node; unsupported nodes go to the placement fallback.</summary>
    public OpSupport Supports(Node node);
    /// <summary>
    /// Compiles a segment for this device, allocating weights, state and activation memory.
    /// </summary>
    /// <param name="segment">The graph segment to compile.</param>
    /// <param name="options">Bounds for symbolic dimensions and feature switches.</param>
    /// <returns>The compiled segment; the caller disposes it.</returns>
    public ICompiledSegment Compile(GraphSegment segment, CompileOptions options);

    /// <summary>
    /// The tiers of precompiled artifacts this device produces and consumes (e.g. a code tier keyed by a device profile and a
    /// binary tier keyed by device and driver), in routing order: a cache key belongs to the first target that claims it
    /// (<see cref="ArtifactTarget.KeyPrefixes"/>). Empty when the device has nothing worth precompiling.
    /// </summary>
    public IReadOnlyList<ArtifactTarget> ArtifactTargets => [];

    /// <summary>
    /// The persistent artifact store this device's compilations consult after the model's own artifact sets and record into (see
    /// <see cref="Runtime.ArtifactStore"/>; per user by default, <see cref="DeviceOptions.UseCompilationCache"/> turns it off), or
    /// <see langword="null"/>.
    /// </summary>
    public ArtifactStore? ArtifactStore => null;

    /// <summary>
    /// What this device's compilations did with kernels and stored code since it was opened: kernels compiled or taken from caches,
    /// pipelines created or taken from stored device code, stored device code rejected. All zero for providers without kernels (the
    /// CPU). Subtract two snapshots for one compilation; a loaded model's share is in its <see cref="ModelLoadStatistics"/>.
    /// </summary>
    public DeviceCodeStatistics CodeStatistics => default;

    /// <summary>
    /// What code generation on this opened device depends on (<see cref="DeviceProfile"/>), so its portable code can be generated
    /// without it (<see cref="IExecutionProvider.CompilePortableAsync"/>), here or on another machine; <see langword="null"/> when the
    /// provider has no portable stage. Its features are <see cref="EnabledFeatures"/>.
    /// </summary>
    public DeviceProfile? CreateProfile() => null;
}
