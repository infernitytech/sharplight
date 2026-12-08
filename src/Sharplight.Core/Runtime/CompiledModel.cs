using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Sharplight.Graph;

namespace Sharplight.Runtime;

/// <summary>
/// A graph compiled onto one or more devices. Executes its segments in order and moves boundary
/// activations between devices through host memory (activations are small compared to weights).
/// </summary>
public sealed class CompiledModel : IDisposable
{
    private readonly ICompiledSegment[] _segments;
    /// <summary>Per segment: the GPU compilation that streams its weights and runs it for large batches (<see cref="PlacementPlan.StreamedSegments"/>), or null.</summary>
    private readonly ICompiledSegment?[] _streamed;
    private readonly int _streamMinRows;
    /// <summary>Streamed-weight memories (<see cref="PlacementOptions.StreamBuffers"/>): streamed segment k uses memory k mod this.</summary>
    private readonly int _streamBuffers;
    /// <summary>Per segment with a streamed compilation: its streamed-weight memory (the compilations alternate between them in segment order).</summary>
    private readonly int[] _streamBufferOf;
    /// <summary>
    /// Per streamed-weight memory: the segment whose weights it holds (its last copy), or -1. A segment whose weights are still there runs on
    /// the GPU for small batches too (decode), without a copy: the last streamed segment of each memory is copied in at load and is the last
    /// one every streaming pass copies, so the memory the GPU keeps for streaming holds one layer's experts between prefills.
    /// </summary>
    private readonly int[] _residentIn;
    /// <summary>
    /// Per streamed segment whose compilation copies only the experts a pass selects (<see cref="IStreamedSegment.StreamsSelectedExperts"/>):
    /// the ids input those experts are read from, else null. A pass of many rows selects only part of a large bank (a 512-token prompt over
    /// 128 experts of top 4 reads about half of them), and the copies over the bus are what such a pass waits for; the copy starts once the
    /// segment before it produced the ids instead of while it runs. The last streamed segment of each memory (the one that stays resident) is
    /// copied whole.
    /// </summary>
    private readonly Value?[] _selectedExpertIds;
    /// <summary>
    /// Per streamed segment of <see cref="_selectedExpertIds"/> and row count: the passes since its last selection when that selected nearly
    /// all experts (<see cref="WholeBankFraction"/>), so its copies start ahead as whole copies again (they overlap the segment before it);
    /// every <see cref="SelectionProbeInterval"/> passes it selects once more, as the routing changes with the text.
    /// </summary>
    private readonly Dictionary<(int Segment, long Rows), int> _wholeBankPasses = [];
    /// <summary>The share of a bank's experts from which a selection copies about as much as the whole bank.</summary>
    private const double WholeBankFraction = 0.9;
    /// <summary>Whole-bank passes between two selections of a segment that selected nearly all experts.</summary>
    private const int SelectionProbeInterval = 8;
    /// <summary>Per segment, whether the current run copies its selected experts (<see cref="SelectsExperts"/>, decided when the run starts).</summary>
    private readonly bool[] _selectingNow;
    /// <summary>
    /// Segments that hold only next-layer expert predictions (<see cref="PlacementPlanner.PredictionNodes"/>): what a pass skips when the
    /// expert store says it need not predict (<see cref="Experts.ExpertStore.PredictsPass"/>). Nothing else reads their outputs.
    /// </summary>
    private readonly bool[] _predictionOnly;
    /// <summary>A value [T, ...] the prediction segments read, whose rows are the pass's; null without prediction segments (or a store).</summary>
    private readonly Value? _predictionRows;
    /// <summary>
    /// Per CPU segment of routed experts: its GPU compilation that copies in only the experts a pass selects
    /// (<see cref="CompileOptions.SparseExpertSlots"/>), or null. Small passes (decode) run the slots of every row partly there and partly on the
    /// CPU at the same time (<see cref="RunSplit"/>).
    /// </summary>
    private readonly ICompiledSegment?[] _sparse;

    /// <summary>Reads the CPU segments' mapped weights into the page cache in the background, or null.</summary>
    private MappedWeightWarmup? _warmup;

    /// <summary>Per segment: whether it has a streamed compilation whose expert banks are on disk (never kept resident for decode).</summary>
    private readonly bool[] _diskStreamed;
    /// <summary>
    /// The streamed-weight memory of the layers with experts on disk as a decode tier (<see cref="Experts.DeviceExpertTier"/>), or null: decode
    /// passes of those layers compute the experts it holds with their streamed compilations (<see cref="RunTier"/>).
    /// </summary>
    private readonly Experts.DeviceExpertTier? _tier;
    /// <summary>Per segment with a sparse compilation or decode-tier layer: the expert ids input of its expert products.</summary>
    private readonly Value?[] _sparseIds;
    /// <summary>
    /// Per segment with a sparse compilation whose slots without an expert still produce values (it gathers per-expert table rows by the ids,
    /// e.g. biases): the input of the slot weights that scale every slot before the sum, zeroed for the other side's slots in a split pass.
    /// </summary>
    private readonly Value?[] _slotWeights;
    /// <summary>Per segment with a sparse compilation and rows per pass: how many of a row's slots (expert choices) the GPU takes.</summary>
    private readonly Dictionary<(int Segment, long Rows), SplitBalance> _balances = [];
    /// <summary>Per segment: reused id buffers of the GPU's and the CPU's share of a split pass, and the GPU's outputs.</summary>
    private readonly Dictionary<int, SplitBuffers> _splitBuffers = [];

    /// <summary>
    /// Rows per pass up to which the routed experts of a CPU layer run split between the CPU and the GPU (<c>SHARPLIGHT_SPARSE_EXPERT_ROWS</c>,
    /// default 4; 0 turns the split off): the GPU copies the few experts its share of the slots selects (a decode step of Qwen3.5-122B: 8 of
    /// 256, 21 MB) while the CPU computes the others. Also the rows up to which decode passes of layers with experts on disk take the experts
    /// the decode tier holds (<see cref="RunTier"/>); 0 turns that off too.
    /// </summary>
    internal static int SparseExpertRows { get; } = FeatureToggles.ReadInt("SHARPLIGHT_SPARSE_EXPERT_ROWS") is { } rows && rows >= 0 ? rows : 4;

    /// <summary>
    /// Experts per slot of a sparse compilation at least (a pass of <see cref="SparseExpertRows"/> rows selects at most a quarter of the bank):
    /// with fewer the copies of the selected experts approach a copy of the whole bank, which the streamed compilation already makes.
    /// </summary>
    internal const int SparseMinExpertsPerSlot = 4;

    /// <summary>
    /// Whether split passes give the GPU a fixed half of each row's slots (<see cref="PlacementOptions.ReproducibleSplitDecode"/>) instead of the
    /// share their <see cref="SplitBalance"/> chooses from the pass times: the GPU and the CPU round their products differently, so with a
    /// share that follows the timing the same pass gives different logits from run to run (#1411).
    /// </summary>
    private bool _reproducibleSplit;

    /// <summary>A fixed number of slots per row for the GPU in split passes (<c>SHARPLIGHT_SPARSE_GPU_SLOTS</c>), or null to adapt it.</summary>
    private static int? DiagnosticSparseGpuSlots { get; } = FeatureToggles.ReadInt("SHARPLIGHT_SPARSE_GPU_SLOTS") is { } slots && slots >= 0 ? slots : null;

    /// <summary>With <c>SHARPLIGHT_SEGMENT_TIMING=1</c>: per segment, the host time of its runs (inputs, execution, outputs), the run count and the device, submission and wait times its provider measured.</summary>
    private readonly (long Ticks, int Runs, bool Streamed, SegmentRunTimings Device)[]? _segmentTimes;
    /// <summary>With <c>SHARPLIGHT_SEGMENT_TIMING=1</c>: per segment, the split passes' GPU slots, CPU time, wait for the GPU and host time before the CPU starts, summed.</summary>
    private readonly (long GpuSlots, double CpuMs, double WaitMs, double BeforeMs, int Runs)[]? _splitTimes;
    private static readonly HashSet<Value> s_noSkips = [];
    private readonly Dictionary<Value, byte[]> _hostValues = [];
    /// <summary>Per segment: the inputs it reads from an earlier segment's device memory (<see cref="IDeviceForwardingSegment"/>).</summary>
    private readonly HashSet<Value>[] _forwardedInputs;
    /// <summary>Per segment: the outputs that only reach device-forwarding consumers, so they are never downloaded.</summary>
    private readonly HashSet<Value>[] _deviceOnlyOutputs;
    private readonly Dictionary<Value, string[]> _stringInputs = [];
    private RunParameters? _lastRun;

    /// <summary>The graph that was compiled.</summary>
    public ComputeGraph Graph { get; }
    /// <summary>How the graph was distributed over devices.</summary>
    public PlacementPlan Plan { get; }

    /// <summary>
    /// The state scope of this model's segments (<see cref="CompileOptions.StateScope"/>). A model compiled with it in its options holds no
    /// state buffers of its own for the states the two graphs share (the same <see cref="Models.StateDefinition"/> objects) on a device: it
    /// reads and writes this model's, and its runs are ordered with this model's on the device (e.g. a draft head's context pass,
    /// <see cref="Llm.Serving.MultiSequenceCompilation"/>).
    /// </summary>
    internal object? StateScope { get; private init; }
    /// <summary>The options the graph was compiled with.</summary>
    public CompileOptions Options { get; }
    /// <summary>The compiled segments in execution order.</summary>
    public IReadOnlyList<ICompiledSegment> Segments => _segments;

    /// <summary>
    /// Number of CPU segments of routed experts that also have a GPU compilation streaming their weights, which runs them for large batches
    /// (<see cref="PlacementPlan.StreamedSegments"/>, <see cref="PlacementOptions.StreamExpertsMinRows"/>).
    /// </summary>
    public int StreamedSegmentCount => _streamed.Count(s => s is not null);

    /// <summary>
    /// Number of those CPU segments that also have a GPU compilation copying in only the selected experts (<see cref="CompileOptions.SparseExpertSlots"/>):
    /// passes of up to <c>SHARPLIGHT_SPARSE_EXPERT_ROWS</c> rows (default 4) run their slots split between it and the CPU.
    /// </summary>
    public int SparseSegmentCount => _sparse.Count(s => s is not null);

    /// <summary>Experts the decode tier (<see cref="Experts.DeviceExpertTier"/>) holds now, of all layers with experts on disk.</summary>
    internal int DecodeTierExperts => _tier?.HeldCount ?? 0;

    /// <summary>Decode passes of layers with experts on disk that computed part of their experts from the decode tier (<see cref="RunTier"/>).</summary>
    internal long DecodeTierPasses { get; private set; }

    private CompiledModel(ComputeGraph graph, PlacementPlan plan, CompileOptions options, ICompiledSegment[] segments, ICompiledSegment?[] streamed, int streamMinRows, int streamBuffers,
        int[] streamBufferOf, ICompiledSegment?[] sparse)
    {
        _sparse = sparse;
        _sparseIds = new Value?[segments.Length];
        _slotWeights = new Value?[segments.Length];
        for (int i = 0; i < sparse.Length; i++)
        {
            if (sparse[i] is not null && SparseExpertIds(segments[i].Segment) is { } ids)
            {
                _sparseIds[i] = ids;
                _slotWeights[i] = SlotWeights(segments[i].Segment, ids).Weights;
            }
        }

        _streamBuffers = streamBuffers;
        _streamBufferOf = streamBufferOf;

        Graph = graph;
        Plan = plan;
        Options = options;
        _segments = segments;
        _streamed = streamed;
        _streamMinRows = streamMinRows;
        (_forwardedInputs, _deviceOnlyOutputs) = ForwardOnDevice(graph, segments);
        _segmentTimes = (FeatureToggles.ReadBool("SHARPLIGHT_SEGMENT_TIMING") ?? options.SegmentTiming) ? new (long, int, bool, SegmentRunTimings)[segments.Length] : null;
        _splitTimes = _segmentTimes is null ? null : new (long, double, double, double, int)[segments.Length];
        _residentIn = new int[streamBuffers];
        _residentIn.AsSpan().Fill(-1);
        _diskStreamed = [.. Enumerable.Range(0, segments.Length).Select(i => streamed[i] is not null && HasDiskExperts(segments[i].Segment, options))];
        _tier = CreateTier(segments, streamed, streamBufferOf, options);
        if (streamMinRows > 0)
        {
            // The last streamed segment of each memory: its weights stay there between streaming passes. Not one with experts on disk: it
            // would read its whole layer at load, and decode would run it on the GPU while the CPU's next-layer predictions still read its
            // experts into the cache (and hold those slots for an Acquire that never comes).
            for (int i = streamed.Length - 1; i >= 0; i--)
            {
                if (streamed[i] is IStreamedSegment last && !_diskStreamed[i] && _residentIn[_streamBufferOf[i]] < 0)
                {
                    Stream(i, last);
                }
            }
        }

        _selectedExpertIds = new Value?[segments.Length];
        _selectingNow = new bool[segments.Length];
        (_predictionOnly, _predictionRows) = PredictionSegments(graph, segments, options);
        for (int i = 0; i < streamed.Length; i++)
        {
            if (streamed[i] is IStreamedSegment { StreamsSelectedExperts: true } && !_residentIn.Contains(i))
            {
                _selectedExpertIds[i] = SparseExpertIds(segments[i].Segment);
            }
        }
    }

    /// <summary>
    /// The segments that hold only next-layer expert predictions, and a value the first of them reads whose leading dimension is the pass's rows
    /// (null when there is none or no expert store to ask). A segment counts only when no later segment that is not one of them reads its outputs.
    /// </summary>
    private static (bool[] Only, Value? Rows) PredictionSegments(ComputeGraph graph, ICompiledSegment[] segments, CompileOptions options)
    {
        var only = new bool[segments.Length];
        if (options.DiskExperts is null || !graph.Nodes.Any(n => n.Op == StandardOps.ExpertPrefetch))
        {
            return (only, null);
        }

        var prediction = PlacementPlanner.PredictionNodes(graph);
        for (int i = 0; i < segments.Length; i++)
        {
            var nodes = segments[i].Segment.Nodes;
            only[i] = nodes.Count > 0 && nodes.All(prediction.Contains);
        }

        for (int i = 0; i < segments.Length; i++)
        {
            if (only[i] && (segments[i].Segment.Outputs.Any(graph.Outputs.Values.Contains)
                || Enumerable.Range(i + 1, segments.Length - i - 1).Any(j => !only[j] && segments[j].Segment.Inputs.Intersect(segments[i].Segment.Outputs).Any())))
            {
                only[i] = false;
            }
        }

        int first = Array.IndexOf(only, true);
        var rows = first < 0 ? null : segments[first].Segment.Inputs.FirstOrDefault(v => v.Kind == ValueKind.Intermediate && v.Shape.Rank > 0);
        return (only, rows);
    }

    /// <summary>
    /// The decode tier (<see cref="Experts.DeviceExpertTier"/>) over the layers whose experts are on disk and whose streamed compilations hold
    /// nothing but those banks, when decode passes split (<see cref="SparseExpertRows"/>) and the layers' outputs are sums over the slots;
    /// else null. Sets those layers' <see cref="_sparseIds"/> and <see cref="_slotWeights"/>.
    /// </summary>
    private Experts.DeviceExpertTier? CreateTier(ICompiledSegment[] segments, ICompiledSegment?[] streamed, int[] streamBufferOf, CompileOptions options)
    {
        if (SparseExpertRows <= 0 || options.DiskExperts is not { } store)
        {
            return null;
        }

        var layers = new Experts.DeviceTierLayer?[segments.Length];
        bool any = false;
        for (int i = 0; i < segments.Length; i++)
        {
            var segment = segments[i].Segment;
            if (!_diskStreamed[i] || streamed[i] is not Experts.IDiskExpertBankSegment { DiskBankRanges.Count: > 0, DiskBankExperts: > 0 } banks
                || SparseExpertIds(segment) is not { } ids || !SumsOverSlots(segment) || SlotWeights(segment, ids) is not { Qualifies: true } weights)
            {
                continue;
            }

            var tensors = segment.Nodes.Where(n => n.Op.Name == "MatMulId" && n.Inputs[1].Weight is not null)
                .Select(n => store.Find(n.Inputs[1].Weight!)).OfType<Experts.DiskExpertTensor>().Distinct().ToArray();
            _sparseIds[i] = ids;
            _slotWeights[i] = weights.Weights;
            layers[i] = new Experts.DeviceTierLayer(banks.DiskBankRanges, banks.DiskBankExperts, banks.Segment.DeviceSlot, streamBufferOf[i], tensors,
                experts => banks.FillDiskExperts(experts));
            any = true;
        }

        return any ? new Experts.DeviceExpertTier(layers) : null;
    }

    /// <summary>
    /// Before a decode pass of <paramref name="rows"/> rows: refreshes the decode tier's experts (<see cref="Experts.DeviceExpertTier.Refresh"/>)
    /// in the streamed-weight memories no layer keeps its weights resident in.
    /// </summary>
    private void RefreshTier(long rows)
    {
        if (_tier is null || rows > SparseExpertRows || rows <= 0)
        {
            return;
        }

        long started = Stopwatch.GetTimestamp();
        int copied = _tier.Refresh(buffer => _residentIn[buffer] < 0);
        if (copied > 0 && Options.EffectiveTimingLog is { } timingLog)
        {
            timingLog($"[tier] {copied} experts copied in {Stopwatch.GetElapsedTime(started).TotalMilliseconds:F1} ms; {_tier.HeldCount} held for decode");
        }
    }

    /// <summary>Starts the copy of streamed segment <paramref name="i"/>'s weights into its memory, unless the memory still holds them.</summary>
    private void Stream(int i, IStreamedSegment segment)
    {
        int buffer = _streamBufferOf[i];
        segment.WeightsResident = _residentIn[buffer] == i;
        if (!segment.WeightsResident)
        {
            _tier?.Invalidate(buffer);
            Displace(buffer, i);
        }

        segment.BeginStreaming();
        // A segment with experts on disk copies only for the pass (see the constructor): its memory counts as free after it.
        _residentIn[buffer] = _diskStreamed[i] ? -1 : i;
    }

    /// <summary>
    /// Before streamed segment <paramref name="i"/> copies into streamed-weight memory <paramref name="buffer"/>: the segment whose weights the
    /// memory holds gives them up (<see cref="IStreamedSegment.WeightsResident"/> false), which also ends a copy it started that no execution
    /// consumed. The copy made at load for the last segment of a memory is such a copy: a provider that copies on a worker thread could
    /// otherwise finish it after the first pass's copy of an earlier segment, which then ran on the last segment's weights (#2322).
    /// </summary>
    private void Displace(int buffer, int i)
    {
        int held = _residentIn[buffer];
        if (held >= 0 && held != i && _streamed[held] is IStreamedSegment previous)
        {
            previous.WeightsResident = false;
        }
    }

    /// <summary>Whether an expert product of <paramref name="segment"/> reads a weight whose experts stay on disk (<see cref="CompileOptions.DiskExperts"/>).</summary>
    private static bool HasDiskExperts(GraphSegment segment, CompileOptions options)
        => options.DiskExperts is { } disk && segment.Nodes.Any(n => n.Op.Name == "MatMulId" && n.Inputs[1].Weight is { } w && disk.Find(w) is not null);

    /// <summary>
    /// Starts the copy of streamed segment <paramref name="i"/>'s weights for the pass about to run it: of its expert banks only the experts
    /// the pass selects when it streams selected experts (<see cref="_selectedExpertIds"/>) and the ids are on the host, else all of them.
    /// </summary>
    private void Stream(int i, IStreamedSegment segment, RunParameters parameters)
    {
        int buffer = _streamBufferOf[i];
        if (!_selectingNow[i] || _selectedExpertIds[i] is not { } ids || _residentIn[buffer] == i || !_hostValues.TryGetValue(ids, out var hostIds))
        {
            Stream(i, segment);
            return;
        }

        var expertIds = MemoryMarshal.Cast<byte, int>(hostIds.AsSpan(0, (int)ByteCount(ids, parameters)));
        long rows = ids.Shape.Resolve(parameters.Symbols)[0];
        int experts = _segments[i].Segment.Nodes.Where(n => n.Op.Name == "MatMulId").Max(n => (int)n.Inputs[1].Shape[0].Fixed);
        if (SelectedFraction(expertIds, experts) >= WholeBankFraction)
        {
            _wholeBankPasses[(i, rows)] = 0;
        }
        else
        {
            _wholeBankPasses.Remove((i, rows));
        }

        segment.WeightsResident = false;
        _tier?.Invalidate(buffer);
        Displace(buffer, i);
        segment.BeginStreaming(expertIds);
        _residentIn[buffer] = -1;
    }

    /// <summary>The share of <paramref name="experts"/> experts that <paramref name="expertIds"/> selects.</summary>
    private static double SelectedFraction(ReadOnlySpan<int> expertIds, int experts)
    {
        Span<bool> used = experts <= 4096 ? stackalloc bool[experts] : new bool[experts];
        int count = 0;
        foreach (int id in expertIds)
        {
            if ((uint)id < (uint)experts && !used[id])
            {
                used[id] = true;
                count++;
            }
        }

        return (double)count / experts;
    }

    /// <summary>
    /// Whether streamed segment <paramref name="i"/> copies the experts its pass selects (when its ids are known) rather than its whole
    /// banks ahead: it selects them unless its last selection at this row count selected nearly all experts, and then once every
    /// <see cref="SelectionProbeInterval"/> passes.
    /// </summary>
    private bool SelectsExperts(int i, RunParameters parameters)
    {
        if (_selectedExpertIds[i] is not { } ids)
        {
            return false;
        }

        var key = (i, ids.Shape.Resolve(parameters.Symbols)[0]);
        if (!_wholeBankPasses.TryGetValue(key, out int passes))
        {
            return true;
        }

        _wholeBankPasses[key] = passes + 1;
        return passes + 1 >= SelectionProbeInterval;
    }

    /// <summary>
    /// The GPU compilations of the CPU segments that stream their weights (<see cref="StreamedSegmentCount"/>), in segment order: they run the
    /// segment for large batches, and for small batches while their weights are still in the streamed-weight memory.
    /// </summary>
    public IEnumerable<ICompiledSegment> StreamedSegments => _streamed.OfType<ICompiledSegment>();

    /// <summary>
    /// Connects boundary values whose consumer segment can read them from the producer segment's device memory, and finds the outputs
    /// that then need no download. <c>SHARPLIGHT_DEVICE_FORWARDING=0</c> passes every boundary value through host memory.
    /// </summary>
    private static (HashSet<Value>[] Forwarded, HashSet<Value>[] DeviceOnly) ForwardOnDevice(ComputeGraph graph, ICompiledSegment[] segments)
    {
        var forwarded = segments.Select(_ => new HashSet<Value>()).ToArray();
        var deviceOnly = segments.Select(_ => new HashSet<Value>()).ToArray();
        if (segments.Length < 2 || FeatureToggles.ReadBool("SHARPLIGHT_DEVICE_FORWARDING") is false)
        {
            return (forwarded, deviceOnly);
        }

        var producer = new Dictionary<Value, int>();
        var hostRead = new HashSet<Value>(graph.Outputs.Values);
        for (int i = 0; i < segments.Length; i++)
        {
            foreach (var v in segments[i].Segment.Inputs)
            {
                if (v.Kind != ValueKind.Intermediate || !producer.TryGetValue(v, out int p))
                {
                    continue;
                }

                if (segments[i] is IDeviceForwardingSegment consumer && consumer.TryForwardFrom(v, segments[p]))
                {
                    forwarded[i].Add(v);
                }
                else
                {
                    hostRead.Add(v);
                }
            }

            foreach (var v in segments[i].Segment.Outputs)
            {
                producer[v] = i;
            }
        }

        foreach (var (v, p) in producer)
        {
            if (!hostRead.Contains(v) && forwarded.Any(f => f.Contains(v)))
            {
                deviceOnly[p].Add(v);
            }
        }

        return (forwarded, deviceOnly);
    }

    /// <summary>
    /// Places the graph and compiles every segment on its device.
    /// </summary>
    /// <param name="graph">The graph to compile.</param>
    /// <param name="placement">Devices, fallback, memory reserve and compile options.</param>
    /// <returns>The compiled model; the caller disposes it.</returns>
    /// <exception cref="ArgumentException">No device was given.</exception>
    /// <exception cref="InsufficientMemoryException">A placement group fits on no device and no fallback device is configured.</exception>
    /// <exception cref="NotSupportedException">A node is supported neither by its device nor by the fallback device.</exception>
    public static CompiledModel Compile(ComputeGraph graph, PlacementOptions placement)
    {
        ArgumentNullException.ThrowIfNull(placement);
        placement = WithDynamicBounds(graph, placement.WithProcessOverrides());
        // AQLM products on the dense fallback where the codebook kernels are slow (integrated GPUs) and it fits (#630); decided once per
        // load, not per memory retry.
        graph = Sharplight.Graph.Optimization.CodebookDensification.Apply(graph, placement);
        for (int attempt = 0; ; attempt++)
        {
            var shortfall = new StrongBox<MemoryLack>();
            try
            {
                return CompilePlaced(graph, placement, retryOnStreamingOom: attempt < MaxMemoryRetries, shortfall);
            }
            catch (DeviceOutOfMemoryException e) when (placement.Fallback is not null && attempt < MaxMemoryRetries)
            {
                // The plan's estimate of what a device holds besides weights and state (activations, library workspaces, driver
                // overhead and kernel code, other processes' allocations since the plan) fell short by the headroom the plan thought it
                // left plus what the rest of the plan still needed beyond the free memory: plan again with both kept free in addition
                // (at least MinRetryReserve when the lack is unknown), so more of the model goes to the fallback. Without the headroom
                // a re-plan that keeps only the lack free can place the same groups again (#585: 744 MiB of headroom, 105 MiB more
                // reserve per retry, three identical failures).
                var lack = shortfall.Value;
                long reserve = placement.DeviceReserveBytes + lack.Headroom + (lack.Shortfall > 0 ? lack.Shortfall + RetryMargin : Math.Max(MinRetryReserve, e.RequestedBytes));
                if (placement.Compile.EffectiveTimingLog is { } timingLog)
                {
                    timingLog($"[load] {e.Device}: out of memory for {e.What} ({e.RequestedBytes >> 20} MiB; the rest lacked {lack.Shortfall >> 20} MiB, "
                        + $"the plan left {lack.Headroom >> 20} MiB); placing '{graph.Name}' again with {reserve >> 20} MiB reserved");
                }

                placement = placement.WithReserve(reserve);
            }
        }
    }

    /// <summary>How often <see cref="Compile"/> places a graph again with a larger reserve after a device ran out of memory.</summary>
    private const int MaxMemoryRetries = 3;

    /// <summary>The extra memory a placement after an out-of-memory failure reserves on every device when the shortfall is unknown.</summary>
    private const long MinRetryReserve = 256L << 20;

    /// <summary>Added to a measured shortfall (<see cref="MemoryShortfall"/>) when a graph is placed again after an out-of-memory failure.</summary>
    private const long RetryMargin = 64L << 20;

    /// <summary>
    /// What a device lacked when a compilation ran out of memory (<see cref="MemoryShortfall"/>): the bytes the rest of the plan needed beyond
    /// its free memory (0 when that does not show a lack), and the headroom the plan thought it left there (<see cref="PlacementPlan.HeadroomPerSlot"/>).
    /// </summary>
    private readonly record struct MemoryLack(long Shortfall, long Headroom, IComputeDevice? Device = null);

    /// <summary>
    /// How much less memory <paramref name="device"/> has available now than when <paramref name="plan"/> was made (0 when one of its slots
    /// has a memory limit, which the placement uses instead).
    /// </summary>
    private static long AvailableDrop(PlacementPlan plan, IComputeDevice device)
    {
        var slots = Enumerable.Range(0, plan.Slots.Count).Where(i => plan.Slots[i].Device == device).ToList();
        if (slots.Any(i => plan.Slots[i].MemoryLimit is not null) || !slots.Any(plan.AvailablePerSlot.ContainsKey))
        {
            return 0;
        }

        return Math.Max(0, slots.Where(plan.AvailablePerSlot.ContainsKey).Max(i => plan.AvailablePerSlot[i]) - device.AvailableMemory);
    }

    /// <summary>Per segment still to compile in <see cref="MemoryShortfall"/>: its input and output buffers, stream and launch recordings.</summary>
    private const long SegmentOverheadEstimate = 32L << 20;

    /// <summary>
    /// After an out-of-memory failure during <see cref="CompilePlaced"/>: how many bytes the accelerators lacked for the rest of the plan, the
    /// weights and state of the segments not compiled yet (and the streamed and sparse expert memories when they were not reached) less the
    /// memory still free, the largest over the devices (0 when it does not show a lack), with that device and the headroom the plan left on it.
    /// </summary>
    private static MemoryLack MemoryShortfall(PlacementPlan plan, CompileOptions options, ICompiledSegment?[] compiled, bool twinsCompiled)
    {
        long worst = long.MinValue;
        long headroom = 0;
        IComputeDevice? worstDevice = null;
        foreach (var device in plan.Slots.Where(s => s.Device.Info.Kind != DeviceKind.Cpu).Select(s => s.Device).Distinct())
        {
            // Weights and states the compiled segments of the device hold already (one value read by several segments, e.g. a weight shared
            // by the largest segment and a later one: 34 GiB counted twice made Hy4-flash's retry keep 38 GiB free, #585), and weights
            // other compiled models of the source hold (shared weights), take no new memory.
            var weights = new HashSet<Models.WeightInfo>();
            var states = new HashSet<Models.StateDefinition>();
            for (int i = 0; i < plan.Segments.Count; i++)
            {
                if (compiled[i] is not null && plan.Slots[plan.Segments[i].DeviceSlot].Device == device)
                {
                    foreach (var v in plan.Segments[i].Nodes.SelectMany(n => n.Inputs))
                    {
                        if (v.Weight is { } w)
                        {
                            weights.Add(w);
                        }
                        else if (v.State is { } st)
                        {
                            states.Add(st);
                        }
                    }
                }
            }

            long remaining = 0;
            for (int i = 0; i < plan.Segments.Count; i++)
            {
                var segment = plan.Segments[i];
                if (compiled[i] is not null || plan.Slots[segment.DeviceSlot].Device != device)
                {
                    continue;
                }

                remaining += SegmentOverheadEstimate;
                foreach (var v in segment.Nodes.SelectMany(n => n.Inputs))
                {
                    if (v.Weight is { } w)
                    {
                        if (weights.Add(w) && options.SharedWeights?.IsResident(w) != true)
                        {
                            remaining += w.ByteSize;
                        }
                    }
                    else if (v.State is { } st && states.Add(st))
                    {
                        remaining += PlacementPlanner.StateBytes(st, options);
                    }
                }
            }

            if (!twinsCompiled)
            {
                // One layer's streamed experts and the sparse banks: at most the largest streamed segment's weights twice.
                remaining += 2 * plan.StreamedSegments.Where(kv => plan.Slots[kv.Value].Device == device)
                    .Select(kv => plan.Segments[kv.Key].Nodes.SelectMany(n => n.Inputs).Where(v => v.Weight is not null).Select(v => v.Weight!).Distinct().Sum(w => w.ByteSize))
                    .DefaultIfEmpty(0).Max();
            }

            long lack = remaining - device.AvailableMemory;
            if (lack > worst)
            {
                worst = lack;
                worstDevice = device;
                headroom = plan.HeadroomPerSlot.Where(kv => plan.Slots[kv.Key].Device == device).Sum(kv => kv.Value);
            }
        }

        return new MemoryLack(Math.Max(0, worst), headroom, worstDevice);
    }

    /// <summary>
    /// Places the graph (its dynamic bounds already added) and compiles every segment on its device: the largest segment of each accelerator
    /// first (<see cref="CompileOrder"/>), then the streamed compilations, then the rest. With <paramref name="retryOnStreamingOom"/> a streamed
    /// compilation that runs out of memory fails the compilation (the caller places the graph again with more memory kept free) instead of
    /// leaving its segment to the CPU for prefill.
    /// </summary>
    /// <param name="graph">The graph to compile.</param>
    /// <param name="placement">Devices, fallback, memory reserve and compile options.</param>
    /// <param name="retryOnStreamingOom">Whether a streamed compilation that runs out of memory fails the compilation.</param>
    /// <param name="shortfall">Set, when a device runs out of memory, to what the rest of the plan lacked (<see cref="MemoryShortfall"/>).</param>
    private static CompiledModel CompilePlaced(ComputeGraph graph, PlacementOptions placement, bool retryOnStreamingOom, StrongBox<MemoryLack> shortfall)
    {
        var ct = placement.Compile.CancellationToken;
        ct.ThrowIfCancellationRequested();
        var placing = new LoadProgressCounter(placement.Compile.Progress, LoadStage.Placing, 1, graph.Name);
        // Narrow products of one x (a gated DeltaNet layer's β / α) become one product over their concatenated rows (#1214).
        graph = Sharplight.Graph.Optimization.NarrowProductMerging.Merge(graph);
        // Weights larger than a device's largest buffer (Vulkan without sparse binding) become row ranges, which the planner then places (#747).
        graph = Sharplight.Graph.Optimization.WeightSplitting.Split(graph, LargestWeightBuffer(placement));
        var plan = PlacementPlanner.Plan(graph, placement);
        if (Experts.ExpertPrediction.Rewrite(graph, plan, placement.Compile.DiskExperts) is { } predicted)
        {
            // Next-layer expert prediction between the layers whose experts stay on disk: place the graph with the prediction nodes.
            graph = predicted;
            plan = PlacementPlanner.Plan(graph, placement);
        }

        placing.Complete();
        // Segments report through one combined count per stage.
        var progress = placement.Compile.Progress is { } target ? new SegmentProgress(target) : null;
        // A scope given by the caller is another compiled model's (StateScope): this one then shares its states.
        var scope = placement.Compile.StateScope ?? new object();
        var segmentOptions = (progress is null ? placement.Compile : placement.Compile.WithProgress(progress)).WithStateScope(scope);
        var compiled = new ICompiledSegment[plan.Segments.Count];
        int buffers = Math.Clamp(placement.StreamBuffers, 1, 2);
        var streamed = new ICompiledSegment?[plan.Segments.Count];
        var streamBufferOf = StreamBuffersOf(plan, buffers);
        var sparse = new ICompiledSegment?[plan.Segments.Count];
        var order = CompileOrder(plan);
        var segmentIo = plan.Slots.Select((s, i) => SegmentIoPlan.CopiesOn(s.Device) > 0 ? SegmentIoPlan.Create(graph, plan, i, placement.Compile) : null).ToArray();
        bool twinsCompiled = false;
        var warmup = MappedWeightWarmup.Start(graph, plan, placement.Compile);
        // Devices that prefault the mappings they wrap (Metal) start now, beside lowering and kernel loads (#936).
        var prefetches = StartPrefetches(plan, placement.Compile);
        try
        {
            for (int i = 0; i < order.Indices.Count; i++)
            {
                if (i == order.FirstCount)
                {
                    CompileStreamed(plan, segmentOptions, streamBufferOf, retryOnStreamingOom, streamed, ct);
                    CompileSparse(plan, segmentOptions, sparse, ct);
                    twinsCompiled = true;
                }

                ct.ThrowIfCancellationRequested();
                int index = order.Indices[i];
                var seg = plan.Segments[index];
                compiled[index] = seg.Nodes switch
                {
                    [{ Op.Name: "Loop", Op.Category: OpCategory.ControlFlow }] => new LoopSegment(seg, placement),
                    [{ Op.Category: OpCategory.ControlFlow }] => new IfSegment(seg, placement),
                    _ => LoadStatisticsRecorder.Count(segmentOptions.Progress, plan.Slots[seg.DeviceSlot].Device,
                        () => plan.Slots[seg.DeviceSlot].Device.Compile(seg, segmentOptions with { SegmentIo = segmentIo[seg.DeviceSlot] })),
                };
                progress?.NextSegment();
            }
        }
        catch (Exception e)
        {
            if (e is DeviceOutOfMemoryException)
            {
                shortfall.Value = MemoryShortfall(plan, placement.Compile, compiled, twinsCompiled);
            }

            warmup?.Dispose();
            StopPrefetches(prefetches);
            foreach (var c in compiled.Concat(streamed).Concat(sparse))
            {
                c?.Dispose();
            }

            if (e is DeviceOutOfMemoryException && shortfall.Value.Device is { } lacking)
            {
                // Memory the device still lacks with this attempt freed (other processes, driver allocations that stay) shows in the next
                // placement's reading of the available memory: keep only the rest of the headroom free in addition.
                shortfall.Value = shortfall.Value with { Headroom = Math.Max(0, shortfall.Value.Headroom - AvailableDrop(plan, lacking)) };
            }

            throw;
        }

        // Every segment is compiled: the mappings the devices wrapped were awaited there, the rest are not needed any longer.
        StopPrefetches(prefetches);
        if (placement.Compile.EffectiveTimingLog is { } timingLog)
        {
            foreach (var slot in plan.Slots.Where(s => s.Device.Info.Kind != DeviceKind.Cpu).Distinct())
            {
                var memory = slot.Device.GetMemoryInfo();
                timingLog($"[load] {slot.Device.Info.Name} after compiling '{graph.Name}': {memory.Available >> 20} MiB available, "
                    + $"{memory.UsedByUs >> 20} MiB held, {plan.Segments.Count(s => plan.Slots[s.DeviceSlot] == slot)} segments, {streamed.Count(s => s is not null)} streamed, "
                    + $"{sparse.Count(s => s is not null)} sparse, "
                    + $"{placement.DeviceReserveBytes >> 20} MiB reserved, {(segmentIo[plan.Slots.ToList().IndexOf(slot)]?.Bytes ?? 0) >> 20} MiB shared by values that cross segments");
            }

            if (placement.Fallback is { } fallback)
            {
                int fallbackSlot = plan.Slots.Count - 1;
                timingLog($"[load] groups on {fallback.Device.Info.Name}: " + string.Join(", ", plan.GroupDevice.Where(kv => kv.Value == fallbackSlot).Select(kv => kv.Key)));
            }
        }

        return new CompiledModel(graph, plan, placement.Compile, compiled, streamed, placement.StreamExpertsMinRows, buffers, streamBufferOf, sparse)
        {
            _warmup = warmup,
            _reproducibleSplit = placement.ReproducibleSplitDecode,
            StateScope = scope,
        };
    }

    /// <summary>
    /// Starts the background prefaults of the devices that bring in the mapped weights they wrap (<see cref="IMappedWeightPrefetch"/>), each with
    /// the weights of its segments (the routed experts left on disk excluded).
    /// </summary>
    private static List<IDisposable> StartPrefetches(PlacementPlan plan, CompileOptions options)
    {
        var started = new List<IDisposable>();
        foreach (var group in plan.Segments.GroupBy(s => plan.Slots[s.DeviceSlot].Device))
        {
            if (group.Key is not IMappedWeightPrefetch prefetch)
            {
                continue;
            }

            var weights = new HashSet<Models.WeightInfo>();
            foreach (var v in group.SelectMany(s => s.Nodes).SelectMany(n => n.Inputs))
            {
                if (v.Weight is { } w && options.DiskExperts?.Find(w) is null)
                {
                    weights.Add(w);
                }
            }

            if (weights.Count > 0 && prefetch.StartMappedWeightPrefetch(weights, options) is { } handle)
            {
                started.Add(handle);
            }
        }

        return started;
    }

    /// <summary>Stops the prefaults of <see cref="StartPrefetches"/> and waits for their reads in flight.</summary>
    private static void StopPrefetches(List<IDisposable> prefetches)
    {
        foreach (var p in prefetches)
        {
            p.Dispose();
        }

        prefetches.Clear();
    }

    /// <summary>The smallest <see cref="IComputeDevice.LargestWeightBuffer"/> of the placement's devices (the fallback included).</summary>
    internal static long LargestWeightBuffer(PlacementOptions placement)
        => placement.Devices.Select(s => s.Device).Append(placement.Fallback?.Device).OfType<IComputeDevice>().Select(d => d.LargestWeightBuffer).DefaultIfEmpty(long.MaxValue).Min();

    /// <summary>
    /// The order in which the segments are compiled: on every accelerator the segment with the most nodes first, then the others in graph order.
    /// The segments of a device share one activation arena (<see cref="SharedArena{T}"/>), which a segment that needs more than the arena holds
    /// replaces for itself and the segments after it while the earlier ones keep theirs: compiling the largest segment first (normally the
    /// one with the most nodes, e.g. the layers between routed experts on the CPU) lets the smaller ones share its arena instead of each size
    /// step holding its own (Qwen3.5-122B with the experts of 10 layers on the CPU: 166 + 174 + 274 MiB at 512 rows, now 274).
    /// </summary>
    /// <returns>The segment indices in compile order and how many of them come first (the largest of each accelerator).</returns>
    private static (List<int> Indices, int FirstCount) CompileOrder(PlacementPlan plan)
    {
        var first = plan.Segments.Select((s, i) => (Segment: s, Index: i))
            .Where(x => plan.Slots[x.Segment.DeviceSlot].Device.Info.Kind != DeviceKind.Cpu && x.Segment.Nodes is not [{ Op.Category: OpCategory.ControlFlow }])
            .GroupBy(x => x.Segment.DeviceSlot)
            .Select(g => g.MaxBy(x => x.Segment.Nodes.Count).Index)
            .ToHashSet();
        List<int> indices = [.. first.Order(), .. Enumerable.Range(0, plan.Segments.Count).Where(i => !first.Contains(i))];
        return (indices, first.Count);
    }

    /// <summary>
    /// Compiles, for the streamed segments (<see cref="PlacementPlan.StreamedSegments"/>) whose expert products read one ids input and whose
    /// outputs are sums over the slots, a GPU version for passes of up to <see cref="SparseExpertRows"/> rows that copies only the selected
    /// experts in (<see cref="CompileOptions.SparseExpertSlots"/>) into <paramref name="sparse"/>. Devices that cannot leave the segment out.
    /// </summary>
    private static void CompileSparse(PlacementPlan plan, CompileOptions segmentOptions, ICompiledSegment?[] sparse, CancellationToken ct)
    {
        if (SparseExpertRows <= 0)
        {
            return;
        }

        foreach (var (index, slot) in plan.StreamedSegments.OrderBy(kv => kv.Key))
        {
            var segment = plan.Segments[index];
            if (HasDiskExperts(segment, segmentOptions))
            {
                // Experts on disk: no copies of selected experts (a split with the GPU copying them measured slower on every host, docs/benchmarks.md
                // section 230); decode computes the experts the streamed bank keeps in place instead (the decode tier, RunTier, section 376).
                continue;
            }

            if (!plan.Slots[slot].Device.StreamsSelectedExperts || SparseExpertIds(segment) is not { } ids || !SumsOverSlots(segment)
                || !SlotWeights(segment, ids).Qualifies || segment.Nodes.Any(n => n.Op.Name == "MatMulId" && n.Inputs[1].Shape[0].Fixed / SparseMinExpertsPerSlot < SparseExpertRows * ids.Shape[1].Fixed))
            {
                continue;
            }

            ct.ThrowIfCancellationRequested();
            var twin = new GraphSegment { Graph = segment.Graph, Index = segment.Index, Nodes = segment.Nodes, Inputs = segment.Inputs, Outputs = segment.Outputs, DeviceSlot = slot };
            try
            {
                var compiled = LoadStatisticsRecorder.Count(segmentOptions.Progress, plan.Slots[slot].Device,
                    () => plan.Slots[slot].Device.Compile(twin, segmentOptions.WithSparseExperts(SparseExpertRows, SparseExpertRows * (int)ids.Shape[1].Fixed)));
                if (compiled is IStreamedSegment { CopiesAsynchronously: false })
                {
                    // Its copies would take the host thread before the CPU's share starts: the split would be slower than the CPU alone.
                    compiled.Dispose();
                    throw new NotSupportedException("the expert banks are not page-locked");
                }

                sparse[index] = compiled;
            }
            catch (Exception e) when (e is DeviceOutOfMemoryException or InsufficientMemoryException or NotSupportedException)
            {
                if (segmentOptions.EffectiveTimingLog is { } timingLog)
                {
                    timingLog($"[load] segment {index} has no sparse expert version on {plan.Slots[slot].Device.Info.Name}: {e.Message}");
                }
            }
        }
    }

    /// <summary>The ids input that every expert product (<c>MatMulId</c>) of the segment reads, when there is exactly one with a fixed slot count.</summary>
    private static Value? SparseExpertIds(GraphSegment segment)
    {
        var ids = segment.Nodes.Where(n => n.Op.Name == "MatMulId").Select(n => n.Inputs[2]).Distinct().ToList();
        return ids is [{ Shape.Rank: 2 } only] && !only.Shape[1].IsSymbolic && segment.Inputs.Contains(only) ? only : null;
    }

    /// <summary>
    /// Whether a split pass of the segment gives the sum of its two shares, and the slot weights to zero for that. Slots without an expert
    /// (id -1) give zero rows in expert products; when the segment also reads the ids elsewhere (rows of per-expert tables such as biases),
    /// such a slot has a value, and the pass qualifies only when one input of slot weights ([rows, k] or [rows, k, 1], f32) multiplies the
    /// slots right before a <c>ReduceSum</c> (possibly behind views): zero weights then drop those slots.
    /// </summary>
    private static (bool Qualifies, Value? Weights) SlotWeights(GraphSegment segment, Value ids)
    {
        if (segment.Nodes.All(n => !n.Inputs.Contains(ids) || n.Op.Name == "MatMulId" && n.Inputs[2] == ids))
        {
            return (true, null);
        }

        long k = ids.Shape[1].Fixed;
        var candidates = segment.Inputs.Where(v => v != ids && v.Type == Tensors.DataType.F32 && v.Shape.Rank is 2 or 3 && v.Shape[1] is { IsSymbolic: false } slots
            && slots.Fixed == k && (v.Shape.Rank == 2 || v.Shape[2] is { IsSymbolic: false, Fixed: 1 }) && ScalesSlotsBeforeSum(segment, v)).ToList();
        return candidates is [var weights] ? (true, weights) : (false, null);
    }

    /// <summary>Whether <paramref name="weights"/> reaches, through views, a <c>Mul</c> whose product reaches a <c>ReduceSum</c> through views.</summary>
    private static bool ScalesSlotsBeforeSum(GraphSegment segment, Value weights)
    {
        foreach (var mul in Consumers(segment, weights).Where(n => n.Op.Name == "Mul"))
        {
            if (Consumers(segment, mul.Outputs[0]).Any(n => n.Op.Name == "ReduceSum"))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>The nodes of the segment that read <paramref name="value"/>, directly or through views (the views themselves excluded).</summary>
    private static IEnumerable<Node> Consumers(GraphSegment segment, Value value)
    {
        foreach (var n in segment.Nodes.Where(n => n.Inputs.Contains(value)))
        {
            if (n.Op.Category != OpCategory.View)
            {
                yield return n;
                continue;
            }

            foreach (var behind in Consumers(segment, n.Outputs[0]))
            {
                yield return behind;
            }
        }
    }

    /// <summary>
    /// Whether every output of the segment is an f32 sum over the slot axis (a <c>ReduceSum</c>, possibly behind views), so that the sums of
    /// two passes over disjoint slots add up to the pass over all.
    /// </summary>
    private static bool SumsOverSlots(GraphSegment segment)
    {
        foreach (var output in segment.Outputs)
        {
            var producer = output.Producer;
            while (producer is { Op.Category: OpCategory.View } && segment.Nodes.Contains(producer))
            {
                producer = producer.Inputs[0].Producer;
            }

            if (output.Type != Tensors.DataType.F32 || producer is not { Op.Name: "ReduceSum" } || !segment.Nodes.Contains(producer))
            {
                return false;
            }
        }

        return segment.Outputs.Count > 0;
    }

    /// <summary>
    /// Runs segment <paramref name="i"/> split between its CPU compilation and its sparse GPU compilation when the pass is small enough: the
    /// GPU takes the first slots of every row (it copies in the experts they select), the CPU the others (ids of -1 select no expert), both
    /// at the same time; the outputs, sums over the slots, are added. The GPU's share per segment and row count comes from a
    /// <see cref="SplitBalance"/> fed with the pass times (0: the CPU alone), or is half of the slots with <see cref="_reproducibleSplit"/>.
    /// Segments with experts on disk have no sparse compilation.
    /// </summary>
    /// <returns>False, running nothing, when the segment has no sparse compilation or the pass does not qualify.</returns>
    private bool RunSplit(int i, RunParameters parameters)
    {
        if (_sparse[i] is not { } gpu || _sparseIds[i] is not { } idsValue || _residentIn[_streamBufferOf[i]] == i
            || !_hostValues.TryGetValue(idsValue, out var hostIds))
        {
            return false;
        }

        int k = (int)idsValue.Shape[1].Fixed;
        long rows = idsValue.Shape.Resolve(parameters.Symbols)[0];
        if (rows > SparseExpertRows || rows <= 0)
        {
            return false;
        }

        long passStart = Stopwatch.GetTimestamp();
        if (!_balances.TryGetValue((i, rows), out var balance))
        {
            _balances[(i, rows)] = balance = new SplitBalance(k, k / 2);
        }

        int kg = Math.Clamp(DiagnosticSparseGpuSlots ?? (_reproducibleSplit ? k / 2 : balance.Current), 0, k);
        if (!PrepareSplit(i, idsValue, parameters, out var buffers, out int bytes))
        {
            return false;
        }

        var onGpu = buffers.OnGpu.AsSpan(0, bytes / sizeof(int));
        for (int j = 0; j < onGpu.Length; j++)
        {
            onGpu[j] = j % k < kg;
        }

        RunShares(i, kg > 0 ? gpu : null, idsValue, hostIds, buffers, bytes, parameters, passStart);
        balance.Record(kg, Stopwatch.GetElapsedTime(passStart).TotalMilliseconds);
        return true;
    }

    /// <summary>
    /// Runs a decode pass of segment <paramref name="i"/>, whose experts are on disk, split between the CPU and its streamed compilation when
    /// the device's streamed-weight memory holds some of the experts the pass selects (<see cref="_tier"/>): the streamed compilation
    /// computes those in place (nothing is copied), the CPU the others; the outputs, sums over the slots, are added.
    /// </summary>
    /// <returns>False, running nothing, when the tier holds none of the pass's experts or the pass does not qualify.</returns>
    private bool RunTier(int i, RunParameters parameters)
    {
        if (_tier is null || !_tier.Covers(i) || _sparseIds[i] is not { } idsValue || _streamed[i] is not IStreamedSegment gpu
            || !_hostValues.TryGetValue(idsValue, out var hostIds))
        {
            return false;
        }

        long rows = idsValue.Shape.Resolve(parameters.Symbols)[0];
        if (rows > SparseExpertRows || rows <= 0)
        {
            return false;
        }

        long passStart = Stopwatch.GetTimestamp();
        int bytes = (int)ByteCount(idsValue, parameters);
        var ids = MemoryMarshal.Cast<byte, int>(hostIds.AsSpan(0, bytes));
        _tier.Record(i, ids);
        var held = _tier.Held(i);
        bool any = false;
        foreach (int id in ids)
        {
            any |= (uint)id < (uint)held.Length && held[id];
        }

        if (!any || !PrepareSplit(i, idsValue, parameters, out var buffers, out bytes))
        {
            return false;
        }

        var onGpu = buffers.OnGpu.AsSpan(0, ids.Length);
        for (int j = 0; j < ids.Length; j++)
        {
            onGpu[j] = (uint)ids[j] < (uint)held.Length && held[ids[j]];
        }

        // The memory holds the tier's experts of this layer at their places: the pass copies nothing.
        gpu.WeightsResident = true;
        RunShares(i, gpu, idsValue, hostIds, buffers, bytes, parameters, passStart);
        DecodeTierPasses++;
        return true;
    }

    /// <summary>
    /// Counts the experts a pass of segment <paramref name="i"/> too large for the decode tier selects (<see cref="Experts.DeviceExpertTier.Record"/>,
    /// weighted down by its rows): the routing of the prompt chooses the tier's first experts.
    /// </summary>
    private void RecordPromptExperts(int i, RunParameters parameters)
    {
        if (_tier is null || !_tier.Covers(i) || _sparseIds[i] is not { } idsValue || !_hostValues.TryGetValue(idsValue, out var hostIds))
        {
            return;
        }

        long rows = idsValue.Shape.Resolve(parameters.Symbols)[0];
        if (rows > SparseExpertRows)
        {
            _tier.Record(i, MemoryMarshal.Cast<byte, int>(hostIds.AsSpan(0, (int)ByteCount(idsValue, parameters))),
                Experts.DeviceExpertTier.RefreshPasses / (double)rows);
        }
    }

    /// <summary>
    /// The reused buffers of a split pass of segment <paramref name="i"/> and the bytes of its ids; false when its slot weights are not on
    /// the host or not one per slot.
    /// </summary>
    private bool PrepareSplit(int i, Value idsValue, RunParameters parameters, out SplitBuffers buffers, out int bytes)
    {
        bytes = (int)ByteCount(idsValue, parameters);
        long outBytes = _segments[i].Segment.Outputs.Where(o => IsConsumedAfter(i, o)).Select(o => ByteCount(o, parameters)).DefaultIfEmpty(0).Max();
        if (_slotWeights[i] is { } weightsValue && (!_hostValues.TryGetValue(weightsValue, out _) || ByteCount(weightsValue, parameters) != bytes))
        {
            buffers = null!;
            return false;
        }

        if (!_splitBuffers.TryGetValue(i, out buffers!) || buffers.GpuIds.Length < bytes || buffers.Out.Length < outBytes)
        {
            _splitBuffers[i] = buffers = new SplitBuffers(bytes, outBytes);
        }

        return true;
    }

    /// <summary>
    /// Runs the two shares of a split pass of segment <paramref name="i"/>: the slots <see cref="SplitBuffers.OnGpu"/> marks on
    /// <paramref name="gpu"/> (null: the CPU alone, with the inputs as they are), the others on the CPU (ids of -1 select no expert, slot
    /// weights of 0 drop a slot), both at the same time; the CPU's outputs, sums over the slots, get the GPU's added.
    /// </summary>
    private void RunShares(int i, ICompiledSegment? gpu, Value idsValue, byte[] hostIds, SplitBuffers buffers, int bytes, RunParameters parameters, long passStart)
    {
        var cpu = _segments[i];
        var weightsValue = _slotWeights[i];
        var onGpu = buffers.OnGpu.AsSpan(0, bytes / sizeof(int));
        int gpuSlots = 0;
        if (gpu is not null)
        {
            var all = MemoryMarshal.Cast<byte, int>(hostIds.AsSpan(0, bytes));
            var gpuIds = MemoryMarshal.Cast<byte, int>(buffers.GpuIds.AsSpan(0, bytes));
            var cpuIds = MemoryMarshal.Cast<byte, int>(buffers.CpuIds.AsSpan(0, bytes));
            for (int j = 0; j < all.Length; j++)
            {
                gpuIds[j] = onGpu[j] ? all[j] : -1;
                cpuIds[j] = onGpu[j] ? -1 : all[j];
                gpuSlots += onGpu[j] ? 1 : 0;
            }

            if (weightsValue is not null)
            {
                var weights = MemoryMarshal.Cast<byte, float>(_hostValues[weightsValue].AsSpan(0, bytes));
                var gpuWeights = MemoryMarshal.Cast<byte, float>(buffers.GpuWeights.AsSpan(0, bytes));
                var cpuWeights = MemoryMarshal.Cast<byte, float>(buffers.CpuWeights.AsSpan(0, bytes));
                for (int j = 0; j < weights.Length; j++)
                {
                    gpuWeights[j] = onGpu[j] ? weights[j] : 0f;
                    cpuWeights[j] = onGpu[j] ? 0f : weights[j];
                }
            }
        }

        foreach (var v in cpu.Segment.Inputs)
        {
            if (v == idsValue && gpu is not null)
            {
                gpu.SetInput(v, buffers.GpuIds.AsSpan(0, bytes));
                cpu.SetInput(v, buffers.CpuIds.AsSpan(0, bytes));
            }
            else if (v == weightsValue && gpu is not null)
            {
                gpu.SetInput(v, buffers.GpuWeights.AsSpan(0, bytes));
                cpu.SetInput(v, buffers.CpuWeights.AsSpan(0, bytes));
            }
            else if ((v.Kind == ValueKind.Intermediate || v == idsValue || v == weightsValue) && _hostValues.TryGetValue(v, out var input))
            {
                var data = input.AsSpan(0, (int)ByteCount(v, parameters));
                gpu?.SetInput(v, data);
                cpu.SetInput(v, data);
            }
        }

        gpu?.Execute(parameters);
        long cpuStart = Stopwatch.GetTimestamp();
        double beforeMs = Stopwatch.GetElapsedTime(passStart, cpuStart).TotalMilliseconds;
        cpu.Execute(parameters);
        double cpuMs = Stopwatch.GetElapsedTime(cpuStart).TotalMilliseconds;
        double waitMs = 0;
        foreach (var o in cpu.Segment.Outputs)
        {
            if (!IsConsumedAfter(i, o))
            {
                continue;
            }

            int n = (int)ByteCount(o, parameters);
            if (!_hostValues.TryGetValue(o, out var sum) || sum.Length < n)
            {
                _hostValues[o] = sum = new byte[n];
            }

            cpu.GetOutput(o, sum.AsSpan(0, n));
            if (gpu is null)
            {
                continue;
            }

            long waitStart = Stopwatch.GetTimestamp();
            gpu.GetOutput(o, buffers.Out.AsSpan(0, n));
            waitMs += Stopwatch.GetElapsedTime(waitStart).TotalMilliseconds;
            var total = MemoryMarshal.Cast<byte, float>(sum.AsSpan(0, n));
            var part = MemoryMarshal.Cast<byte, float>(buffers.Out.AsSpan(0, n));
            for (int j = 0; j < total.Length; j++)
            {
                total[j] += part[j];
            }
        }

        if (_splitTimes is not null)
        {
            ref var split = ref _splitTimes[i];
            split = (split.GpuSlots + gpuSlots, split.CpuMs + cpuMs, split.WaitMs + waitMs, split.BeforeMs + beforeMs, split.Runs + 1);
        }
    }

    /// <summary>
    /// The streamed-weight memory of each segment the plan streams (<see cref="PlacementPlan.StreamedSegments"/>): the memories alternate in
    /// segment order (<see cref="PlacementOptions.StreamBuffers"/>).
    /// </summary>
    private static int[] StreamBuffersOf(PlacementPlan plan, int buffers)
    {
        var bufferOf = new int[plan.Segments.Count];
        int ordinal = 0;
        foreach (int index in plan.StreamedSegments.Keys.Order())
        {
            bufferOf[index] = ordinal++ % buffers;
        }

        return bufferOf;
    }

    /// <summary>
    /// Compiles the streamed GPU versions of the segments the plan lists (<see cref="PlacementPlan.StreamedSegments"/>) into
    /// <paramref name="streamed"/>, each with its memory of <paramref name="bufferOf"/>. The last segment of each memory compiles first: it is
    /// copied whole at every streaming pass (it stays resident for decode), so it gets the page-locked sources first where a device page-locks
    /// them within a budget (the others copy only their selected experts). A segment that does not compile (an unsupported kernel; no memory
    /// left unless <paramref name="throwOnOom"/>) keeps running on the CPU only.
    /// </summary>
    private static void CompileStreamed(PlacementPlan plan, CompileOptions segmentOptions, int[] bufferOf, bool throwOnOom, ICompiledSegment?[] streamed, CancellationToken ct)
    {
        var indices = plan.StreamedSegments.Keys.Order().ToList();
        var lastOfBuffer = indices.GroupBy(index => bufferOf[index]).Select(g => g.Max()).ToHashSet();
        var sizesOf = indices.Select(index => (Slot: plan.StreamedSegments[index], Sizes: plan.Segments[index].Weights.Select(v => v.Weight!.ByteSize).OrderDescending().ToList())).ToList();
        foreach (int index in indices.OrderBy(index => lastOfBuffer.Contains(index) ? 0 : 1).ThenBy(index => index))
        {
            ct.ThrowIfCancellationRequested();
            int slot = plan.StreamedSegments[index];
            var slotSizes = sizesOf.Where(s => s.Slot == slot).Select(s => s.Sizes).ToList();
            var options = segmentOptions.WithStreamedWeights(bufferOf[index]) with
            {
                StreamedWeightSizes = [.. Enumerable.Range(0, slotSizes.Max(s => s.Count)).Select(n => slotSizes.Max(s => s.ElementAtOrDefault(n)))],
            };
            var segment = plan.Segments[index];
            var twin = new GraphSegment { Graph = segment.Graph, Index = segment.Index, Nodes = segment.Nodes, Inputs = segment.Inputs, Outputs = segment.Outputs, DeviceSlot = slot };
            try
            {
                streamed[index] = LoadStatisticsRecorder.Count(options.Progress, plan.Slots[slot].Device, () => plan.Slots[slot].Device.Compile(twin, options));
            }
            catch (Exception e) when (e is DeviceOutOfMemoryException && !throwOnOom || e is InsufficientMemoryException or NotSupportedException)
            {
                if (segmentOptions.EffectiveTimingLog is { } timingLog)
                {
                    timingLog($"[load] segment {index} is not streamed to {plan.Slots[slot].Device.Info.Name}: {e.Message}");
                }
            }
        }
    }

    /// <summary>
    /// Before segment <paramref name="i"/> runs, starts the copies of the streamed segments after it whose memory is free: in order, until
    /// one needs a memory that the segment running now or a streamed segment before it still uses (<see cref="PlacementOptions.StreamBuffers"/>).
    /// </summary>
    private void BeginStreamingAhead(int i, RunParameters parameters)
    {
        Span<bool> busy = stackalloc bool[_streamBuffers];
        if (_streamed[i] is not null && Runner(i, parameters) == _streamed[i])
        {
            busy[StreamBufferOf(i)] = true;
        }

        for (int j = i + 1; j < _segments.Length; j++)
        {
            if (_streamed[j] is null)
            {
                continue;
            }

            // A segment that copies the experts its pass selects starts when the ids are known (the segment before it ran).
            if (Runner(j, parameters) is not IStreamedSegment next || busy[StreamBufferOf(j)] || _selectingNow[j] && _residentIn[StreamBufferOf(j)] != j)
            {
                return;
            }

            Stream(j, next);
            busy[StreamBufferOf(j)] = true;
        }
    }

    /// <summary>The streamed-weight memory of streamed segment <paramref name="i"/> (alternating in segment order).</summary>
    private int StreamBufferOf(int i) => _streamBufferOf[i];

    /// <summary>
    /// The segment that runs position <paramref name="i"/>: its streamed GPU version when the pass has enough rows or the streamed-weight
    /// memory still holds its weights, else the segment.
    /// </summary>
    private ICompiledSegment Runner(int i, RunParameters parameters)
    {
        if (_streamed[i] is not { } streamed || _streamMinRows <= 0)
        {
            return _segments[i];
        }

        if (_residentIn[_streamBufferOf[i]] == i)
        {
            return streamed;
        }

        var inputs = _segments[i].Segment.Inputs;
        long rows = inputs.Count > 0 && inputs[0].Shape.Rank > 0 ? inputs[0].Shape.Resolve(parameters.Symbols)[0] : 0;
        return rows >= _streamMinRows ? streamed : _segments[i];
    }

    /// <summary>
    /// Adds the upper bounds of the graph's data-dependent symbols (<see cref="ComputeGraph.DynamicSymbols"/>) to the symbol bounds, so providers size
    /// buffers and specialize kernels for them like for any caller-bound symbol. Bounds are evaluated in creation order, so a bound may refer
    /// to earlier dynamic symbols.
    /// </summary>
    private static PlacementOptions WithDynamicBounds(ComputeGraph graph, PlacementOptions placement)
    {
        if (graph.DynamicSymbols.Count == 0)
        {
            return placement;
        }

        var compile = placement.Compile;
        foreach (var (name, bound) in graph.DynamicSymbols)
        {
            long value = bound.IsSymbolic ? compile.Bound(bound.Symbol!) : bound.Fixed;
            compile = compile.WithSymbolBounds([new(name, Math.Max(1, value))]);
        }

        return placement.WithCompile(compile);
    }

    /// <summary>
    /// The actual shape of a graph output after <see cref="Run"/>: symbolic dimensions are evaluated with the caller's bindings and the values
    /// data-dependent ops wrote into <paramref name="parameters"/>.
    /// </summary>
    /// <param name="name">Output name.</param>
    /// <param name="parameters">The parameters passed to the last <see cref="Run"/>.</param>
    public long[] OutputShape(string name, RunParameters parameters) => Graph.Outputs[name].Shape.Resolve(parameters.Symbols);

    /// <summary>Device memory held on accelerators (segments placed on non-CPU devices): what counts against GPU memory budgets.</summary>
    public long AcceleratorMemoryBytes
        => _segments.Where(s => Plan.Slots[s.Segment.DeviceSlot].Device.Info.Kind != DeviceKind.Cpu).Sum(s => s.DeviceMemoryBytes);

    /// <summary>
    /// Memory held by all segments on whatever device they run: weights (a memory-mapped CPU weight counts as resident), activation arenas and
    /// state such as KV caches. Unlike <see cref="AcceleratorMemoryBytes"/> it includes CPU segments, so a model loaded on the CPU reports what it occupies.
    /// </summary>
    public long ResidentMemoryBytes => _segments.Sum(s => s.DeviceMemoryBytes);

    /// <summary>
    /// Whether every segment can run (<see cref="ICompiledSegment.CanExecute"/>). False for a model compiled for a device profile without
    /// the device (offline precompilation): <see cref="SetInput(Value, ReadOnlySpan{byte})"/> then ignores the segments that cannot run, so
    /// the setup of the clients that compile it (fixed block tables, ...) works, and <see cref="Run"/> fails.
    /// </summary>
    public bool CanExecute => _segments.All(s => s.CanExecute) && _streamed.Concat(_sparse).All(s => s is null || s.CanExecute);

    /// <summary>
    /// Supplies a graph input for the next <see cref="Run"/> (dense logical layout). Segments that cannot run (<see cref="ICompiledSegment.CanExecute"/>)
    /// do not take it.
    /// </summary>
    public void SetInput(Value input, ReadOnlySpan<byte> data)
    {
        foreach (var s in _segments)
        {
            if (s.CanExecute && s.Segment.Inputs.Contains(input))
            {
                s.SetInput(input, data);
            }
        }

        // Plain loops, no Concat: SetInput runs several times per pass (#1525).
        SetInput(_streamed, input, data);
        SetInput(_sparse, input, data);
    }

    private static void SetInput(ICompiledSegment?[] segments, Value input, ReadOnlySpan<byte> data)
    {
        foreach (var s in segments)
        {
            if (s is not null && s.CanExecute && s.Segment.Inputs.Contains(input))
            {
                s.SetInput(input, data);
            }
        }
    }

    /// <summary>Typed overload of <see cref="SetInput(Value, ReadOnlySpan{byte})"/>.</summary>
    public void SetInput<T>(Value input, ReadOnlySpan<T> data) where T : unmanaged
        => SetInput(input, MemoryMarshal.AsBytes(data));

    /// <summary>
    /// Supplies the first <paramref name="bytes"/> bytes of <paramref name="input"/> for the next <see cref="Run"/> from <paramref name="source"/>'s
    /// output <paramref name="output"/> (from <paramref name="outputByteOffset"/>, dense logical layout, as its last run left it), device to device
    /// (<see cref="IDeviceInputCopySegment"/>), as <see cref="SetInput(Value, ReadOnlySpan{byte})"/> would with those bytes read back.
    /// </summary>
    /// <returns>
    /// False when some segment that takes the input cannot copy from the output's producer (another device or provider, a streamed or sparse
    /// segment); the caller then reads the bytes back and sets them. A false return may leave the input partly written.
    /// </returns>
    public bool TrySetInputFrom(Value input, CompiledModel source, string output, long outputByteOffset, long bytes)
    {
        if (!source.Graph.Outputs.TryGetValue(output, out var v) || v.Type != input.Type)
        {
            return false;
        }

        var producer = source._segments.LastOrDefault(s => s.Segment.Outputs.Contains(v));
        if (producer is null || !producer.CanExecute || _streamed.Concat(_sparse).Any(s => s is not null && s.Segment.Inputs.Contains(input)))
        {
            return false;
        }

        bool any = false;
        foreach (var s in _segments)
        {
            if (!s.CanExecute || !s.Segment.Inputs.Contains(input))
            {
                continue;
            }

            if (s is not IDeviceInputCopySegment copy || !copy.TryCopyInputFrom(input, 0, producer, v, outputByteOffset, bytes))
            {
                return false;
            }

            any = true;
        }

        return any;
    }

    /// <summary>
    /// Supplies a string graph input (<see cref="Tensors.DataType.Str"/>) for the next <see cref="Run"/>, in row-major order. The strings are
    /// added to <see cref="RunParameters.Strings"/> when the run starts.
    /// </summary>
    /// <exception cref="ArgumentException"><paramref name="input"/> is not a string value.</exception>
    public void SetInput(Value input, ReadOnlySpan<string> strings)
    {
        if (input.Type != Tensors.DataType.Str)
        {
            throw new ArgumentException($"Input '{input.Name}' is {input.Type}, not a string tensor.", nameof(input));
        }

        _stringInputs[input] = strings.ToArray();
    }

    /// <summary>Reads a string graph output (<see cref="Tensors.DataType.Str"/>) after <see cref="Run"/>, in row-major order.</summary>
    /// <exception cref="InvalidOperationException">Called before <see cref="Run"/>.</exception>
    public void GetOutput(string name, Span<string> destination)
    {
        var run = _lastRun ?? throw new InvalidOperationException("GetOutput called before Run.");
        var handles = new int[destination.Length];
        GetOutput(name, MemoryMarshal.AsBytes(handles.AsSpan()));
        for (int i = 0; i < handles.Length; i++)
        {
            destination[i] = run.Strings[handles[i]];
        }
    }

    /// <summary>
    /// Executes all segments in order, forwarding boundary activations through host memory. Not thread-safe: one run at a time per instance.
    /// </summary>
    /// <param name="parameters">
    /// Bindings for symbolic dimensions and runtime scalars; must cover every caller-bound symbol and scalar the graph uses. Data-dependent ops
    /// add the values of their symbols (<see cref="ComputeGraph.DynamicSymbols"/>) to <see cref="RunParameters.Symbols"/>.
    /// </param>
    public void Run(RunParameters parameters)
    {
        _lastRun = parameters;
        parameters.Strings.Clear();
        foreach (var (input, strings) in _stringInputs)
        {
            var handles = new int[strings.Length];
            for (int i = 0; i < strings.Length; i++)
            {
                handles[i] = parameters.Strings.Add(strings[i]);
            }

            SetInput(input, MemoryMarshal.AsBytes(handles.AsSpan()));
        }

        for (int i = 0; i < _segments.Length; i++)
        {
            _selectingNow[i] = SelectsExperts(i, parameters);
        }

        if (_tier is not null && _sparseIds.FirstOrDefault(v => v is not null) is { } tierIds)
        {
            RefreshTier(tierIds.Shape.Resolve(parameters.Symbols)[0]);
        }

        // Decode passes skip the next-layer predictions while the expert cache holds what they select (results do not depend on them).
        bool skipPredictions = _predictionRows is { } predictionRows && Options.DiskExperts is { } store
            && !store.PredictsPass(predictionRows.Shape.Resolve(parameters.Symbols)[0]);
        for (int i = 0; i < _segments.Length; i++)
        {
            if (skipPredictions && _predictionOnly[i])
            {
                BeginStreamingAhead(i, parameters);
                continue;
            }

            long started = _segmentTimes is null ? 0 : Stopwatch.GetTimestamp();
            if (RunSplit(i, parameters) || RunTier(i, parameters))
            {
                if (_segmentTimes is not null)
                {
                    ref var split = ref _segmentTimes[i];
                    split = (split.Ticks + Stopwatch.GetTimestamp() - started, split.Runs + 1, true, split.Device);
                }

                continue;
            }

            var seg = Runner(i, parameters);
            RecordPromptExperts(i, parameters);
            if (seg is IStreamedSegment streamed && seg == _streamed[i])
            {
                Stream(i, streamed, parameters);
            }

            BeginStreamingAhead(i, parameters);

            // Forward activations produced by earlier segments.
            var inputs = seg.Segment.Inputs;
            for (int k = 0; k < inputs.Count; k++) // indexed: a foreach boxes the list's enumerator on every pass (#1525)
            {
                var v = inputs[k];
                if (v.Kind == ValueKind.Intermediate && !_forwardedInputs[i].Contains(v) && _hostValues.TryGetValue(v, out var bytes))
                {
                    seg.SetInput(v, bytes.AsSpan(0, (int)ByteCount(v, parameters)));
                }
            }

            var skip = SkippedDownloads(i, parameters);
            if (skip.Count == 0)
            {
                seg.Execute(parameters);
            }
            else
            {
                seg.Execute(parameters, skip);
            }

            // Pull values needed by later segments.
            if (i < _segments.Length - 1)
            {
                var outputs = seg.Segment.Outputs;
                for (int k = 0; k < outputs.Count; k++)
                {
                    var o = outputs[k];
                    if (!IsConsumedAfter(i, o) || _deviceOnlyOutputs[i].Contains(o))
                    {
                        continue;
                    }

                    var n = ByteCount(o, parameters);
                    if (!_hostValues.TryGetValue(o, out var buf) || buf.Length < n)
                    {
                        _hostValues[o] = buf = new byte[n];
                    }

                    seg.GetOutput(o, buf.AsSpan(0, (int)n));
                }
            }

            if (_segmentTimes is not null)
            {
                ref var time = ref _segmentTimes[i];
                time = (time.Ticks + Stopwatch.GetTimestamp() - started, time.Runs + 1, seg != _segments[i], time.Device + seg.LastRunTimings);
            }
        }
    }

    /// <summary>
    /// With <see cref="CompileOptions.SegmentTiming"/> (or <c>SHARPLIGHT_SEGMENT_TIMING=1</c>), the host time per run of every segment since the last call (inputs, execution and the outputs
    /// later segments read; an asynchronous segment's device time shows where it is waited for), one line per segment; else null. Clears the times.
    /// </summary>
    public string? TakeSegmentTimings()
    {
        if (_segmentTimes is null)
        {
            return null;
        }

        var lines = new System.Text.StringBuilder();
        double total = 0;
        for (int i = 0; i < _segmentTimes.Length; i++)
        {
            var (ticks, runs, streamed, timings) = _segmentTimes[i];
            double ms = runs == 0 ? 0 : ticks * 1000.0 / Stopwatch.Frequency / runs;
            total += ms;
            string device = streamed ? "streamed" : Plan.Slots[_segments[i].Segment.DeviceSlot].Device.Info.Kind.ToString();
            lines.Append(CultureInfo.InvariantCulture, $"  segment {i,3} {device,-8} {ms,8:F3} ms/run ({runs} runs)");
            if (timings.GpuMs > 0)
            {
                lines.Append(CultureInfo.InvariantCulture, $", device {timings.GpuMs / runs:F3} ms, submit {timings.SubmitMs / runs:F3} ms, wait {timings.WaitMs / runs:F3} ms");
            }

            if (_splitTimes![i] is { Runs: > 0 } split)
            {
                lines.Append(CultureInfo.InvariantCulture,
                    $", split: {(double)split.GpuSlots / split.Runs:F2} GPU slots, before the CPU {split.BeforeMs / split.Runs:F3} ms, CPU {split.CpuMs / split.Runs:F3} ms, wait for the GPU {split.WaitMs / split.Runs:F3} ms");
            }

            lines.AppendLine();
        }

        lines.Append(CultureInfo.InvariantCulture, $"  total {total:F3} ms/run");
        Array.Clear(_segmentTimes);
        Array.Clear(_splitTimes!);
        return lines.ToString();
    }

    /// <summary>
    /// Prepares every segment's work for a run with these symbol bindings and skipped outputs without running it (see
    /// <see cref="ICompiledSegment.Prepare"/>): providers that record work per shape record it now instead of at the first such run.
    /// Data-dependent symbols are prepared at their compile-time bounds, as runs record them.
    /// </summary>
    /// <param name="parameters">Symbol bindings and <see cref="RunParameters.SkipOutputs"/> of the runs to come; inputs are not read.</param>
    public void Prepare(RunParameters parameters)
    {
        for (int i = 0; i < _segments.Length; i++)
        {
            _segments[i].Prepare(parameters, SkippedDownloads(i, parameters));
        }
    }

    private bool IsConsumedAfter(int segment, Value v)
    {
        for (int i = segment + 1; i < _segments.Length; i++)
        {
            if (_segments[i].Segment.Inputs.Contains(v))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Outputs of segment <paramref name="segment"/> that are not read back: graph outputs listed in <see cref="RunParameters.SkipOutputs"/>
    /// that no later segment needs, and the outputs that only reach device-forwarding consumers.
    /// </summary>
    private HashSet<Value> SkippedDownloads(int segment, RunParameters parameters)
    {
        if (parameters.SkipOutputs.Count == 0)
        {
            return _deviceOnlyOutputs[segment].Count == 0 ? s_noSkips : _deviceOnlyOutputs[segment];
        }

        var skip = new HashSet<Value>(_deviceOnlyOutputs[segment]);
        foreach (var name in parameters.SkipOutputs)
        {
            if (Graph.Outputs.TryGetValue(name, out var v) && _segments[segment].Segment.Outputs.Contains(v) && !IsConsumedAfter(segment, v))
            {
                skip.Add(v);
            }
        }

        return skip;
    }

    /// <summary>Reads a graph output after <see cref="Run"/>.</summary>
    public void GetOutput(string name, Span<byte> destination)
    {
        var v = Graph.Outputs[name];
        var seg = LastProducer(v);
        seg.GetOutput(v, destination);
    }

    /// <summary>
    /// Reads <c>destination.Length</c> bytes of a graph output starting at <paramref name="byteOffset"/> (dense logical layout)
    /// after <see cref="Run"/>. Several threads may read disjoint ranges at once when the producing segment supports partial
    /// reads (<see cref="IPartialOutputSegment"/>); otherwise the output is read whole and sliced.
    /// </summary>
    /// <exception cref="InvalidOperationException">Called before <see cref="Run"/>.</exception>
    public void GetOutput(string name, long byteOffset, Span<byte> destination)
    {
        var v = Graph.Outputs[name];
        var seg = LastProducer(v);
        if (seg is IPartialOutputSegment partial)
        {
            partial.GetOutput(v, byteOffset, destination);
            return;
        }

        var run = _lastRun ?? throw new InvalidOperationException("GetOutput called before Run.");
        var whole = new byte[ByteCount(v, run)];
        seg.GetOutput(v, whole);
        whole.AsSpan(checked((int)byteOffset), destination.Length).CopyTo(destination);
    }

    // The last segment producing v (a loop, no closure: read once per pass, #1525).
    private ICompiledSegment LastProducer(Value v)
    {
        for (int i = _segments.Length - 1; i >= 0; i--)
        {
            if (_segments[i].Segment.Outputs.Contains(v))
            {
                return _segments[i];
            }
        }

        throw new InvalidOperationException($"No segment produces '{v.Name}'.");
    }

    /// <summary>Typed overload of <see cref="GetOutput(string, Span{byte})"/>.</summary>
    public void GetOutput<T>(string name, Span<T> destination) where T : unmanaged
        => GetOutput(name, MemoryMarshal.AsBytes(destination));

    /// <summary>
    /// Whether <see cref="Run"/> can return before the device finishes: the last segment executes asynchronously
    /// (<see cref="ICompiledSegment.ExecutesAsynchronously"/>), so work between <see cref="Run"/> and the first <see cref="GetOutput(string, Span{byte})"/> overlaps it.
    /// </summary>
    public bool RunsAsynchronously => _segments.Length > 0 && _segments[^1].ExecutesAsynchronously;

    /// <summary>
    /// Whether some segment keeps its work recorded per shape (<see cref="ICompiledSegment.RecordsShapes"/>), so a run of a shape that ran
    /// before is cheaper than the first run of a new one.
    /// </summary>
    public bool RecordsShapes => _segments.Any(s => s.RecordsShapes);

    /// <summary>Where the most recent <see cref="Run"/> spent its time, summed over the segments (diagnostics).</summary>
    public SegmentRunTimings LastRunTimings
    {
        get
        {
            var sum = default(SegmentRunTimings);
            foreach (var s in _segments)
            {
                sum += s.LastRunTimings;
            }

            return sum;
        }
    }

    /// <summary>Clears the persistent state (KV caches, recurrent state) of every segment, starting a new sequence.</summary>
    public void ResetState()
    {
        foreach (var s in _segments)
        {
            s.ResetState();
        }
    }

    /// <summary>Whether every segment can copy rows of its persistent state (<see cref="CopyStateRows"/>).</summary>
    public bool CanCopyStateRows => _segments.All(s => s.CanCopyStateRows);

    /// <summary>
    /// Copies <paramref name="count"/> rows of the outermost dimension of the named states, from row <paramref name="from"/> on, to
    /// the rows from <paramref name="to"/> on, in order with <see cref="Run"/> (e.g. a sequence slot's recurrent state into a spare row of
    /// a multi-sequence graph and back, or one paged KV block's rows into another). Returns false, copying nothing, when a segment cannot
    /// copy state.
    /// </summary>
    /// <param name="states">State names (<see cref="Models.StateDefinition.Name"/>); each must have a fixed outermost dimension.</param>
    /// <param name="from">First source row.</param>
    /// <param name="to">First destination row.</param>
    /// <param name="count">Rows to copy (the source and destination ranges must not overlap).</param>
    /// <exception cref="ArgumentException">The ranges overlap.</exception>
    public bool CopyStateRows(IReadOnlyCollection<string> states, int from, int to, int count = 1)
    {
        if (!CanCopyStateRows)
        {
            return false;
        }

        if (from == to || states.Count == 0 || count <= 0)
        {
            return true;
        }

        if (Math.Abs((long)from - to) < count)
        {
            throw new ArgumentException("The source and destination rows overlap.", nameof(count));
        }

        foreach (var s in _segments)
        {
            s.CopyStateRows(states, from, to, count);
        }

        return true;
    }

    internal static long ByteCount(Value v, RunParameters p) => v.Type.ByteSize(v.Shape.Elements(p.Symbols));

    /// <summary>Whether <see cref="Dispose"/> ran: the segments' device memory is released (<see cref="Tasks.TaskModel.DeviceMemoryBytes"/> skips it).</summary>
    internal bool IsDisposed => Volatile.Read(ref _disposed) != 0;

    private int _disposed;

    /// <summary>Releases the compiled segments and their device memory.</summary>
    public void Dispose()
    {
        Volatile.Write(ref _disposed, 1);
        _warmup?.Dispose();
        foreach (var s in _segments)
        {
            s.Dispose();
        }

        foreach (var s in _streamed.Concat(_sparse))
        {
            s?.Dispose();
        }
    }
}
