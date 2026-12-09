using System.Buffers;
using System.Diagnostics;
using System.Globalization;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Runtime.Experts;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.WebGpu.Interop;

namespace Sharplight.WebGpu;

/// <summary>
/// A compiled segment on a <see cref="WebGpuDevice"/>: a WebGPU buffer per buffer of the program (activations and the values crossing
/// segments in memory shared with the graph's other segments, #2291), the weights uploaded once, and per
/// execution the runtime scalars and launch parameters written, the selected kernel variants dispatched in one compute pass (WebGPU
/// orders the storage accesses of consecutive dispatches) and submitted. Each launch binds its parameters (8-byte pointers as
/// storage buffer slot and byte offset, then the 4-byte scalars; the layout of the Vulkan provider's push constants) at binding 0
/// and the buffers its pointers address at bindings 1 + slot, each as a window that starts at the lowest address the launch uses.
/// </summary>
/// <remarks>
/// <para>
/// Streamed weights (#2186, <see cref="CompileOptions.StreamWeights"/>): the streamed segments of a graph share one buffer per weight rank and
/// <see cref="CompileOptions.StreamBuffer"/> (<see cref="WebGpuDevice.SharedArenas"/>), filled with queue writes before each execution
/// (WebGPU has no host-mapped device memory). Queue writes copy the bytes when called and take effect in queue order, after the
/// submissions before them and before the ones after, so a segment writing a memory another one used has nothing to wait for. Within the
/// dispatches the memory is still read-only (<see cref="LaunchPlan.ReadOnlySlots"/>). Sparse expert banks (<see cref="CompileOptions.SparseExpertSlots"/>)
/// hold the selected experts in slot order, written the same way at each execution, which then runs on a worker thread (the host's copies
/// overlap the CPU's share of the pass); experts on disk are written from the expert cache's slots.
/// </para>
/// <para>
/// Memory shared by the segments of one graph on the device (#2291, as Vulkan's): each activation buffer (the lowering's liveness-packed
/// arena and its scratch buffers) by name, and the inputs and outputs that cross segments at their places in the memory of
/// <see cref="CompileOptions.SegmentIo"/> (<see cref="WebGpuBuffer.View"/>; a launch's window then starts at the view's offset).
/// </para>
/// <para>
/// Not yet (#2093, #2132): shared weights between models, no transfer-queue overlap and no recording reuse beyond cached bind groups.
/// </para>
/// </remarks>
internal sealed class WebGpuSegment : IDiskExpertBankSegment, IProfiledSegment
{
    /// <summary>Bytes reserved per launch in the parameter buffer (WebGPU's default storage offset alignment).</summary>
    private const int ParameterStride = WgslGridFold.ParameterBlock;

    private const long UploadChunkBytes = 8 << 20;

    /// <summary>Queue-written bytes after which they are submitted, so the implementation can free their staging memory.</summary>
    private const long SubmitWriteBytes = 64 << 20;

    /// <summary>Launches timed per query set resolve when profiling (two of WebGPU's at most 4,096 queries per set each).</summary>
    private const int ProfileChunk = 1024;

    // SHARPLIGHT_WEBGPU_READONLY_WEIGHTS=0 binds weights read-write with atomic loads like every other buffer (#2132; an A/B switch).
    private static readonly bool s_readOnlyWeights = FeatureToggles.ReadBool("SHARPLIGHT_WEBGPU_READONLY_WEIGHTS") ?? true;

    // Launches of an execution's first submission (#2132; SHARPLIGHT_WEBGPU_SUBMIT_DISPATCHES, 0 = one submission per execution): an
    // execution is submitted in pieces so the GPU overlaps the recording of the rest.
    private static readonly int s_submitDispatches = Math.Max(0, FeatureToggles.ReadInt("SHARPLIGHT_WEBGPU_SUBMIT_DISPATCHES") ?? 32);

    // Growth of the pieces after the first (#2461; SHARPLIGHT_WEBGPU_SUBMIT_GROWTH, 1 = even pieces as before #2461): every submission
    // costs the GPU ~19 µs on an RTX 4090 (wgpu adds two command buffers and the driver idles between submissions), and the host records
    // a launch faster than the GPU runs it, so later pieces can be larger while the GPU still never waits for the host.
    private static readonly double s_submitGrowth = Math.Max(1, FeatureToggles.ReadDouble("SHARPLIGHT_WEBGPU_SUBMIT_GROWTH") ?? 1.5);

    // SHARPLIGHT_WEBGPU_READBACK_IN_RUN=0 reads every output with a submission of its own after the execution (#2475; an A/B switch).
    // On: the ranges a caller read after the last execution are copied into the segment's read-back buffer in the execution's last piece,
    // so reading them maps that buffer without one more submission (~19 µs of GPU time each on an RTX 4090, #2461).
    private static readonly bool s_readBackInRun = FeatureToggles.ReadBool("SHARPLIGHT_WEBGPU_READBACK_IN_RUN") ?? true;

    /// <summary>Ranges above this size are not copied ahead (#2475): read-back memory and copy time for reads that are rare and large.</summary>
    private const ulong MaxReadBackBytes = 16 << 20;

    /// <summary>Offset alignment of the ranges in the read-back buffer (mapping needs 8; 256 keeps copies on whole cache lines).</summary>
    private const ulong ReadBackAlignment = 256;

    // SHARPLIGHT_WEBGPU_CONSTANT_SLOTS=0 leaves the pointer arguments' slots to the parameters instead of compiling them in (#2132; A/B).
    private static readonly bool s_constantSlots = FeatureToggles.ReadBool("SHARPLIGHT_WEBGPU_CONSTANT_SLOTS") ?? true;

    // SHARPLIGHT_WEBGPU_READONLY_VALUES=0 binds only weights read-only, every other buffer read-write (#2460; an A/B switch). wgpu orders
    // two dispatches of a pass unless every buffer both bind is read-only in both.
    private static readonly bool s_readOnlyValues = FeatureToggles.ReadBool("SHARPLIGHT_WEBGPU_READONLY_VALUES") ?? true;

    // SHARPLIGHT_WEBGPU_REORDER=0 records the launches in program order instead of the Vulkan provider's barrier batches (#2460; A/B).
    private static readonly bool s_reorder = FeatureToggles.ReadBool("SHARPLIGHT_WEBGPU_REORDER") ?? true;

    // SHARPLIGHT_WEBGPU_TRANSITIONS=0 records no transition dispatches before barrier batches (#2460; an A/B switch).
    private static readonly bool s_transitions = FeatureToggles.ReadBool("SHARPLIGHT_WEBGPU_TRANSITIONS") ?? true;

    // SHARPLIGHT_WEBGPU_FOLD_TRANSITIONS=0 records a batch's transition as an empty dispatch of its own (#2460) instead of binding its buffers
    // read-only in extra bindings of the batch's first launch (#2641; an A/B switch). The empty dispatch costs a launch and a barrier of its
    // own right before the first launch's: one per layer of an LLM's decode step (the K / V cells the rope batch reads).
    private static readonly bool s_foldTransitions = FeatureToggles.ReadBool("SHARPLIGHT_WEBGPU_FOLD_TRANSITIONS") ?? true;

    // SHARPLIGHT_WEBGPU_LIST_LAUNCHES=1 prints the recording order Stats counts (#2460): per launch its batch start, wgpu's barrier and
    // the buffers it binds (r: read-only, w: read-write), and the transition dispatches.
    private static readonly bool s_listLaunches = FeatureToggles.ReadBool("SHARPLIGHT_WEBGPU_LIST_LAUNCHES") ?? false;

    // wgpu's state of a buffer within a compute pass (#2460): not used yet, read-only storage, read-write storage.
    private const byte Unused = 0;
    private const byte ReadOnly = 1;
    private const byte ReadWrite = 2;

    private readonly WebGpuDevice _dev;
    private readonly KernelProgram _program;
    private readonly CompileOptions _options;
    private readonly Dictionary<BufferDecl, WebGpuBuffer> _buffers = [];
    private readonly HashSet<BufferDecl> _borrowed = [];
    /// <summary>
    /// Buffers shared with the graph's other segments on the device (<see cref="WebGpuDevice.SharedArenas"/>): streamed weights, sparse banks,
    /// activations and the memory of the segments' inputs and outputs.
    /// </summary>
    private readonly Dictionary<BufferDecl, SharedArenaBuffer<WebGpuBuffer>> _sharedArenas = [];
    /// <summary>With <see cref="CompileOptions.StreamWeights"/>: the weight buffers, written in before every execution (see <see cref="StreamWeights"/>).</summary>
    private readonly List<BufferDecl> _streamedWeights = [];
    /// <summary>The expert banks of the streamed weights with a host address per expert and their experts (<see cref="BeginStreaming(ReadOnlySpan{int})"/>).</summary>
    private readonly Dictionary<BufferDecl, int> _streamedBanks = [];
    /// <summary>The whole expert banks of a streamed compilation whose experts are on disk, filled from the expert cache's slots.</summary>
    private readonly List<StreamedDiskBank<BufferDecl>> _streamedDisk = [];
    /// <summary>With <see cref="CompileOptions.SparseExpertSlots"/>: the expert ids input, the experts of the banks and the gathered tables.</summary>
    private readonly SparseExpertLayout? _sparse;
    /// <summary>The experts the last <see cref="SetInput"/> of the ids selected, in slot order (written in at the next execution).</summary>
    private readonly SparseExpertSelection? _sparseSelection;
    /// <summary>With <see cref="CompileOptions.SparseExpertSlots"/>: the expert banks and tables, with the bytes of one expert.</summary>
    private readonly List<(BufferDecl Buffer, long ExpertBytes)> _sparseWeights = [];
    private readonly Dictionary<KernelLaunch, LaunchPlan> _plans = [];
    /// <summary>The WebGPU buffers behind the program's buffers, numbered (<see cref="LaunchPlan.Handles"/>), with their sizes.</summary>
    private readonly Dictionary<nint, int> _handleIds = [];
    private readonly List<WebGpuBuffer> _handles = [];
    /// <summary>
    /// wgpu's state of each handle in the open compute pass, as the launches recorded so far left it (#2460): valid where
    /// <see cref="_handleEpochs"/> holds <see cref="_passEpoch"/>, <see cref="Unused"/> elsewhere.
    /// </summary>
    private byte[] _handleStates = [];
    private int[] _handleEpochs = [];
    private int _passEpoch = 1;
    /// <summary>Scratch of <see cref="TransitionsOf"/>: the states within a barrier batch, the handles the batch writes and the transitions.</summary>
    private readonly Dictionary<int, byte> _batchStates = [];
    private readonly HashSet<int> _batchWrites = [];
    private readonly List<int> _transitions = [];
    /// <summary>Recording order of each launch set (<see cref="HazardTracker.Order(IReadOnlyList{KernelLaunch}, Bindings, bool, Dictionary{string, ValueTuple{int, bool}[]}, int)"/>).</summary>
    private readonly Dictionary<string, (int Index, bool BarrierBefore)[]> _orders = [];
    /// <summary>The recording order of each launch list (0 the program, 1 its resets) per reorder flag and symbol values (<see cref="Order"/>, #2484).</summary>
    private readonly Dictionary<(int Scope, bool Reorder, string Symbols), List<(KernelLaunch Launch, int Index, KernelVariant Variant, bool BarrierBefore)>> _selections = [];
    /// <summary>Most entries <see cref="_selections"/> keeps (step shapes: row counts of decode, prefill chunks, ...).</summary>
    private const int MaxSelections = 256;
    /// <summary>Bind groups of the transition dispatches, by the handles they bind.</summary>
    private readonly Dictionary<string, nint> _transitionGroups = [];
    private readonly Dictionary<(KernelLaunch Launch, CompiledKernel Kernel, bool Folded), WebGpuPipeline> _pipelines = [];
    /// <summary>The pipelines of launches that bind a transition's buffers too (#2641), by their number; null where the device can't.</summary>
    private readonly Dictionary<(KernelLaunch Launch, CompiledKernel Kernel, bool Folded, int Transitions), WebGpuPipeline?> _transitionPipelines = [];
    /// <summary>Bind groups by launch, layout, parameter block (-1 with immediates) and the handles of a folded transition (#2641; "" for none).</summary>
    private readonly Dictionary<(KernelLaunch Launch, nint Layout, int Base, string Transitions), nint> _bindGroups = [];
    private readonly nint[] _dummies;
    private nint _parameters;
    private nint _querySet;
    private nint _queryResolve;
    private double _profileMs;
    private SegmentRunTimings _lastRunTimings;
    private IDisposable? _inputStatistics;
    private int _parameterLaunches;
    private byte[] _parameterShadow = [];

    // Whether a pipeline of this segment reads its parameters from the parameter buffer; while every one takes them as immediate data
    // (#2292) the buffer is not written.
    private bool _parameterBufferRead;
    private long _unsubmittedWrites;
    /// <summary>The copy <see cref="BeginStreaming()"/> started on a worker thread, until an execution waits for it.</summary>
    private Task? _streaming;
    /// <summary>A sparse segment's execution running on a worker thread (<see cref="ExecutesAsynchronously"/>), until the next call waits for it.</summary>
    private Task? _pendingRun;
    private bool _weightsResident;
    private bool _disposed;
    /// <summary>The ranges read after executions (#2475): those read since the last execution are copied ahead at the end of the next.</summary>
    private readonly List<ReadBackRange> _readBacks = [];
    private nint _readBackBuffer;
    private ulong _readBackSize;
    /// <summary>The context's <see cref="WebGpuContext.WorkEpoch"/> after the last execution's read-back copies; -1 when none hold.</summary>
    private long _readBackEpoch = -1;

    internal WebGpuSegment(WebGpuDevice dev, GraphSegment segment, KernelProgram program, CompileOptions options)
    {
        _dev = dev;
        _program = program;
        _options = options;
        Segment = segment;
        if (options.StreamWeights && options.SparseExpertSlots > 0)
        {
            _sparse = SparseExpertLayout.Of(segment);
            _sparseSelection = new SparseExpertSelection(_sparse.Experts, options.SparseExpertSlots);
        }

        var ctx = dev.Context;
        _dummies = new nint[dev.Code.BufferSlots];
        lock (dev.Gate)
        {
            try
            {
                long bytes = 0;
                IReadOnlyDictionary<BufferDecl, (int Rank, long Bytes)>? streamRanks = null;
                IReadOnlyDictionary<WeightInfo, int>? banks = null;
                var segmentIo = SegmentIoBuffers.Of(program, segment, options);
                foreach (var b in program.Buffers)
                {
                    ulong size = AlignUp((ulong)Math.Max(16, b.Bytes), 4);
                    if (b.Kind == BufferKind.Weight && b.Weight is not null && _sparse is { } sparse)
                    {
                        // A segment's own scope when the graph gives none: its banks are then its own.
                        bytes += AllocateSparseWeight(b, sparse, options.StateScope ?? this);
                        continue;
                    }

                    // Streamed weights: the streamed segments of one graph on this device share the buffers, by the weights' rank in size.
                    if (b.Kind == BufferKind.Weight && options.StreamWeights && _sparse is null && options.StateScope is { } streamScope)
                    {
                        streamRanks ??= StreamedWeightRanks.Of(program, options);
                        bytes += ShareArena(streamScope, $"stream{options.StreamBuffer}:{streamRanks[b].Rank}", AlignUp((ulong)Math.Max(16, streamRanks[b].Bytes), 4), b);
                        _streamedWeights.Add(b);
                        if (b.Weight is { } onDisk && b.Repack == WeightRepack.None && b.InitialData is null && options.DiskExperts?.Find(onDisk) is { } disk
                            && b.Bytes == onDisk.ByteSize && b.Bytes % disk.Experts == 0)
                        {
                            _streamedDisk.Add(new StreamedDiskBank<BufferDecl>(b, disk));
                            continue;
                        }

                        banks ??= StreamedExpertBanks.Of(segment);
                        if (b.Weight is { } streamed && banks.TryGetValue(streamed, out int experts) && b.Repack == WeightRepack.None && b.InitialData is null
                            && b.Bytes == streamed.ByteSize && b.Bytes % experts == 0 && WeightSourceMemory.HasPartPointers(streamed.Source, experts))
                        {
                            _streamedBanks[b] = experts;
                        }

                        continue;
                    }

                    // The segments of one graph on this device run one after another (queue order) and share their transient buffers
                    // (#2291, as Vulkan's arenas). Not a sparse segment's: it runs on a worker thread (ExecutesAsynchronously).
                    if (b.Kind == BufferKind.Activations && _sparse is null && options.StateScope is { } arenaScope)
                    {
                        bytes += ShareArena(arenaScope, b.Name, size, b);
                        continue;
                    }

                    // The values that cross the graph's segments on this device share one memory by their live ranges (a value one
                    // segment leaves to a later one has one place for both; SharedSegmentIoCopies).
                    if (segmentIo.TryGetValue(b, out var io))
                    {
                        bytes += ShareArena(options.StateScope!, $"segment-io{options.SegmentIo!.DeviceSlot}", AlignUp((ulong)options.SegmentIo.Bytes, 4), b);
                        _buffers[b] = _buffers[b].View((ulong)io.Offset, size);
                        continue;
                    }

                    var sharedStates = b.Kind == BufferKind.State && b.State is not null && options.StateScope is { } scope
                        ? dev.SharedStates.GetOrCreateValue(scope) : null;
                    if (sharedStates is not null && sharedStates.TryGetValue(b.State!, out var existing))
                    {
                        _buffers[b] = existing;
                        _borrowed.Add(b);
                        continue;
                    }

                    var buffer = new WebGpuBuffer(ctx.CreateBuffer(size, WgpuBufferUsage.Storage | WgpuBufferUsage.CopyDst | WgpuBufferUsage.CopySrc), size);
                    _buffers[b] = buffer;
                    sharedStates?.Add(b.State!, buffer);
                    bytes += (long)size;
                }

                DeviceMemoryBytes = bytes;
                if (options.EffectiveTimingLog is { } timingLog)
                {
                    // Where the memory goes (#2291): the program's buffers by kind (shared ones at their own size, allocated once per graph).
                    var kinds = program.Buffers.GroupBy(x => x.Kind)
                        .Select(g => string.Create(CultureInfo.InvariantCulture, $"{g.Key} {g.Count()} x {g.Sum(x => Math.Max(16, x.Bytes)) / 1048576.0:F2} MiB"));
                    var activations = program.Buffers.Where(x => x.Kind == BufferKind.Activations).OrderByDescending(x => x.Bytes)
                        .Select(x => string.Create(CultureInfo.InvariantCulture, $"{x.Name} {x.Bytes / 1048576.0:F2}"));
                    timingLog(string.Create(CultureInfo.InvariantCulture,
                        $"[load] webgpu segment {segment.Index}: {bytes / 1048576.0:F2} MiB allocated; buffers {string.Join(", ", kinds)} (activations: {string.Join(", ", activations)})"));
                }
                foreach (var buffer in _buffers.Values)
                {
                    HandleId(buffer);
                }

                foreach (var launch in program.Launches.Concat(program.ResetLaunches))
                {
                    _plans[launch] = Plan(launch);
                }

                UploadWeights();
                KernelLaunch.WaitForKernels(program.ResetLaunches, options.CancellationToken);
                Run(program.ResetLaunches, new Bindings(new Dictionary<string, long>()));
                if (program.InputStatistics.Count > 0)
                {
                    ZeroInputStatistics([.. program.InputStatistics.Select(st => st.Buffer)]);
                    _inputStatistics = InputStatisticsReadback.Register(program, FlushInputStatistics);
                }
            }
            catch
            {
                Dispose();
                throw;
            }
        }
    }

    /// <inheritdoc />
    public GraphSegment Segment { get; }

    /// <inheritdoc />
    public long DeviceMemoryBytes { get; private set; }

    /// <inheritdoc />
    /// <remarks>
    /// Host time of the most recent execution (#2132): writing the launch parameters and recording the dispatches (<c>RecordMs</c>),
    /// finishing and submitting the commands (<c>SubmitMs</c>) and reading data-dependent counts back (<c>WaitMs</c>); <c>GpuMs</c> only
    /// while profiling.
    /// </remarks>
    public SegmentRunTimings LastRunTimings => _lastRunTimings;

    /// <summary>
    /// Per-launch GPU timing (#2132): every launch runs in a compute pass of its own with timestamp queries, read back after each
    /// execution. Needs the device's <c>timestamp-query</c> feature (else nothing is recorded). Defaults to on with <c>SHARPLIGHT_WEBGPU_PROFILE=1</c>.
    /// </summary>
    public bool Profile { get; set; } = FeatureToggles.ReadBool("SHARPLIGHT_WEBGPU_PROFILE") ?? false;

    /// <inheritdoc />
    /// <remarks>The sum of the launches' times of the most recent profiled execution; 0 without <see cref="Profile"/>.</remarks>
    public double LastGpuMs => Profile ? _profileMs : 0;

    /// <summary>Accumulated GPU time per launch name while <see cref="Profile"/> is on.</summary>
    public Dictionary<string, (double Ms, int Count, double MinMs)> ProfileData { get; } = [];

    /// <inheritdoc />
    IReadOnlyDictionary<string, (double Ms, int Count, double MinMs)> IProfiledSegment.ProfileData => ProfileData;

    /// <inheritdoc />
    public void ResetProfile() => ProfileData.Clear();

    /// <inheritdoc />
    public string ProfileReport(int top = 30)
    {
        double total = ProfileData.Values.Sum(v => v.Ms);
        var sb = new System.Text.StringBuilder(string.Create(CultureInfo.InvariantCulture, $"GPU time {total:F2} ms\n"));
        foreach (var (k, v) in ProfileData.OrderByDescending(kv => kv.Value.Ms).Take(top))
        {
            sb.AppendLine(string.Create(CultureInfo.InvariantCulture, $"{v.Ms,10:F3} ms {100 * v.Ms / total,5:F1}% {v.Count,6}x  min {v.MinMs * 1000,8:F1} us  {k}"));
        }

        return sb.ToString();
    }

    /// <inheritdoc />
    /// <remarks>
    /// The barriers wgpu records between the launches (#2460): before a launch that binds a buffer read-write which an earlier launch of the
    /// compute pass bound, or binds read-only a buffer an earlier one bound read-write (the transition dispatches' own included). Counted
    /// from the pipelines created so far (else from the slots the launch asks to bind read-only), in the passes of Run's submissions.
    /// </remarks>
    public (int Dispatches, int Barriers) Stats(long tokens)
    {
        // The pass state is the recording's: under the device's gate.
        lock (_dev.Gate)
        {
            return CountBarriers(new Bindings(_program.Symbols.ToDictionary(s => s, _ => tokens)));
        }
    }

    private (int Dispatches, int Barriers) CountBarriers(Bindings bindings)
    {
        var ordered = Order(_program.Launches, bindings, s_reorder);
        int barriers = 0;
        _passEpoch++;
        for (int i = 0; i < ordered.Count; i++)
        {
            var (launch, _, variant, before) = ordered[i];
            if (s_submitDispatches > 0 && i > 0 && i % s_submitDispatches == 0)
            {
                // A submission ends the compute pass (Run).
                _passEpoch++;
            }

            bool foldedTransition = false, moved = false;
            if (s_transitions && (i == 0 || before))
            {
                int end = i + 1;
                while (end < ordered.Count && !ordered[end].BarrierBefore)
                {
                    end++;
                }

                if (end - i > 1 && TransitionsOf(ordered, i, end, m => KnownReadOnlySlots(ordered[m].Launch, ordered[m].Variant)) > 0)
                {
                    // Folded into the launch (#2641): one dispatch, so one barrier for both. Assumes the pipeline drops its unused slots.
                    foldedTransition = s_foldTransitions && _plans[launch].Order.Count + _transitions.Count <= _dev.Code.BufferSlots;
                    moved = Track(_transitions, ReadOnly);
                    barriers += moved && !foldedTransition ? 1 : 0;
                    if (s_listLaunches)
                    {
                        Console.Error.WriteLine($"[webgpu {i}] {(moved && !foldedTransition ? "(barrier) " : "")}transition{(foldedTransition ? " (folded into the next launch)" : "")} "
                            + string.Join(' ', _transitions.Select(h => HandleName(h) + ":r")));
                    }
                }
            }

            uint readOnly = KnownReadOnlySlots(launch, variant);
            bool barrier = Track(_plans[launch], readOnly) | (foldedTransition && moved);
            barriers += barrier ? 1 : 0;
            if (s_listLaunches)
            {
                var plan = _plans[launch];
                Console.Error.WriteLine($"[webgpu {i}]{(before ? " |" : "")}{(barrier ? " (barrier)" : "")} {launch.Name} "
                    + string.Join(' ', plan.Order.Select((b, k) => $"{b.Name}:{((readOnly & (1u << k)) != 0 ? 'r' : 'w')}")));
            }
        }

        _passEpoch++;
        return (ordered.Count, barriers);
    }

    // The recording order of the launches that run for the bindings (HazardTracker's barrier batches; program order without reorder),
    // memoized by the bound symbol values (#2484): the variant conditions and the order are functions of the bindings alone (the Vulkan
    // provider reuses a recording per symbol values on the same grounds), while selecting them scans every launch's conditions — ~66 us
    // per decode step for Qwen3-0.6B Q8_0's 1,237 launches with int_dot. Decode steps bind the same values (the past length is a runtime
    // scalar), so they reuse one list. Callers must not change the returned list.
    private List<(KernelLaunch Launch, int Index, KernelVariant Variant, bool BarrierBefore)> Order(IReadOnlyList<KernelLaunch> launches, Bindings bindings, bool reorder)
    {
        int scope = ReferenceEquals(launches, _program.Launches) ? 0 : ReferenceEquals(launches, _program.ResetLaunches) ? 1 : -1;
        if (scope < 0)
        {
            return HazardTracker.Order(launches, bindings, reorder, _orders, 2);
        }

        var key = (scope, reorder, SelectionKey(bindings));
        if (!_selections.TryGetValue(key, out var ordered))
        {
            if (_selections.Count >= MaxSelections)
            {
                _selections.Clear();
            }

            ordered = HazardTracker.Order(launches, bindings, reorder, _orders, scope);
            _selections[key] = ordered;
        }

        return ordered;
    }

    // The bound symbol values in symbol order ("N=1;R=1;"): the whole input of the variant conditions.
    private static string SelectionKey(Bindings bindings)
    {
        var values = bindings.Values;
        if (values.Count == 0)
        {
            return "";
        }

        string[] names = new string[values.Count];
        int n = 0;
        foreach (var name in values.Keys)
        {
            names[n++] = name;
        }

        Array.Sort(names, StringComparer.Ordinal);
        var key = new System.Text.StringBuilder(16 * names.Length);
        foreach (var name in names)
        {
            key.Append(name).Append('=').Append(values[name].ToString(CultureInfo.InvariantCulture)).Append(';');
        }

        return key.ToString();
    }

    // The slots a launch binds read-only: its pipeline's, else the plan's request.
    private uint KnownReadOnlySlots(KernelLaunch launch, KernelVariant variant)
    {
        foreach (bool folded in (ReadOnlySpan<bool>)[false, true])
        {
            if (_pipelines.TryGetValue((launch, variant.Kernel, folded), out var pipeline))
            {
                return pipeline.ReadOnlySlots;
            }
        }

        return _plans[launch].ReadOnlySlots;
    }

    // The program buffers behind a handle, for diagnostics.
    private string HandleName(int handle) => string.Join('/', _buffers.Where(kv => kv.Value.Handle == _handles[handle].Handle).Select(kv => kv.Key.Name).Distinct().Take(3));

    // The number of the WebGPU buffer behind a program buffer.
    private int HandleId(WebGpuBuffer buffer)
    {
        if (!_handleIds.TryGetValue(buffer.Handle, out int id))
        {
            _handleIds[buffer.Handle] = id = _handles.Count;
            _handles.Add(buffer);
            Array.Resize(ref _handleStates, _handles.Count);
            Array.Resize(ref _handleEpochs, _handles.Count);
        }

        return id;
    }

    // Records a dispatch binding the plan's slots (read-only where readOnly says) in the pass state; true when wgpu puts a barrier before it.
    private bool Track(LaunchPlan plan, uint readOnly)
    {
        bool barrier = false;
        for (int slot = 0; slot < plan.Handles.Length; slot++)
        {
            barrier |= Track(plan.Handles[slot], (readOnly & (1u << slot)) != 0 ? ReadOnly : ReadWrite);
        }

        return barrier;
    }

    // Records a dispatch binding the handles with one usage; true when wgpu puts a barrier before it.
    private bool Track(List<int> handles, byte usage)
    {
        bool barrier = false;
        foreach (int handle in handles)
        {
            barrier |= Track(handle, usage);
        }

        return barrier;
    }

    // wgpu skips the barrier for a buffer only on its first use in the pass and from read-only to read-only (whole buffers, not ranges).
    private bool Track(int handle, byte usage)
    {
        byte state = _handleEpochs[handle] == _passEpoch ? _handleStates[handle] : Unused;
        _handleEpochs[handle] = _passEpoch;
        _handleStates[handle] = usage;
        return state != Unused && (state != ReadOnly || usage != ReadOnly);
    }

    /// <summary>
    /// Fills <see cref="_transitions"/> with the handles that launches after the first of the barrier batch [<paramref name="start"/>,
    /// <paramref name="end"/>) bind read-only while the pass holds them read-write from before the batch (#2460): each would cost a barrier
    /// of its own between the batch's launches, so a transition dispatch moves them to read-only before the batch. Handles the batch writes
    /// stay out (their barriers come anyway).
    /// </summary>
    /// <returns>The number of handles.</returns>
    private int TransitionsOf(List<(KernelLaunch Launch, int Index, KernelVariant Variant, bool BarrierBefore)> ordered, int start, int end,
        Func<int, uint> readOnlySlots)
    {
        _transitions.Clear();
        _batchStates.Clear();
        _batchWrites.Clear();
        var masks = new uint[end - start];
        for (int m = start; m < end; m++)
        {
            var plan = _plans[ordered[m].Launch];
            uint readOnly = masks[m - start] = readOnlySlots(m);
            for (int slot = 0; slot < plan.Handles.Length; slot++)
            {
                if ((readOnly & (1u << slot)) == 0)
                {
                    _batchWrites.Add(plan.Handles[slot]);
                }
            }
        }

        for (int m = start; m < end; m++)
        {
            var plan = _plans[ordered[m].Launch];
            for (int slot = 0; slot < plan.Handles.Length; slot++)
            {
                int handle = plan.Handles[slot];
                byte usage = (masks[m - start] & (1u << slot)) != 0 ? ReadOnly : ReadWrite;
                if (!_batchStates.TryGetValue(handle, out byte state))
                {
                    state = _handleEpochs[handle] == _passEpoch ? _handleStates[handle] : Unused;
                }

                if (m > start && usage == ReadOnly && state == ReadWrite && !_batchWrites.Contains(handle))
                {
                    _transitions.Add(handle);
                }

                _batchStates[handle] = usage;
            }
        }

        return _transitions.Count;
    }

    // Records the transition dispatches of _transitions: no workgroups, the handles bound read-only (as many per dispatch as the device's
    // storage buffer slots allow).
    private void DispatchTransitions()
    {
        int perDispatch = _dev.Code.BufferSlots + 1;
        for (int first = 0; first < _transitions.Count; first += perDispatch)
        {
            int n = Math.Min(perDispatch, _transitions.Count - first);
            var pipeline = _dev.TransitionPipeline(n);
            string key = string.Join(',', _transitions.Skip(first).Take(n));
            if (!_transitionGroups.TryGetValue(key, out nint group))
            {
                var entries = new WebGpuBinding[n];
                ulong maxBinding = _dev.Summary.Limits.MaxStorageBufferBindingSize;
                for (int k = 0; k < n; k++)
                {
                    var buffer = _handles[_transitions[first + k]];
                    entries[k] = new WebGpuBinding((uint)k, buffer.Handle, 0, Math.Min(buffer.BufferSize, maxBinding) / 4 * 4);
                }

                group = _dev.Context.CreateBindGroup(pipeline.Layout, entries);
                _transitionGroups[key] = group;
            }

            _dev.Context.Dispatch(pipeline.Pipeline, group, 0, 1, 1);
        }

        Track(_transitions, ReadOnly);
    }

    /// <inheritdoc />
    public void SetInput(Value value, ReadOnlySpan<byte> data)
    {
        if (!_program.InputRefs.TryGetValue(value, out var r))
        {
            return;
        }

        WaitForPendingRun();
        if (_sparse is { } sparse && value == sparse.Ids)
        {
            data = _sparseSelection!.Remap(data);
        }

        lock (_dev.Gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var buffer = _buffers[r.Buffer];
            if ((ulong)data.Length > buffer.Size - (ulong)r.ByteOffset)
            {
                throw new ArgumentException($"Input {value.Name}: {data.Length} bytes exceeds the compiled maximum ({r.Buffer.Bytes}). Increase CompileOptions.MaxTokens.");
            }

            Write(buffer, (ulong)r.ByteOffset, data);
        }
    }

    /// <inheritdoc />
    /// <remarks>A sparse segment (<see cref="CompileOptions.SparseExpertSlots"/>) returns at once: see <see cref="ExecutesAsynchronously"/>.</remarks>
    public void Execute(RunParameters parameters)
    {
        ArgumentNullException.ThrowIfNull(parameters);
        WaitForPendingRun();
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_streamedWeights.Count > 0)
        {
            StreamWeights();
        }

        var slots = new uint[64];
        foreach (var (name, slot) in _program.ScalarSlots)
        {
            slots[slot] = parameters.Scalars.TryGetValue(name, out var v) ? (uint)v
                : throw new ArgumentException($"Runtime scalar '{name}' not provided.");
        }

        var symbols = new Dictionary<string, long>(parameters.Symbols);
        foreach (var symbol in _program.ProducedSymbols.Keys)
        {
            symbols[symbol] = _options.Bound(symbol);
        }

        int[] selected = _sparseSelection is { } selection ? [.. selection.Selected] : [];
        if (ExecutesAsynchronously)
        {
            _pendingRun = _dev.QueueCopy(() =>
            {
                lock (_dev.Gate)
                {
                    ObjectDisposedException.ThrowIf(_disposed, this);
                    RunExecution(slots, symbols, selected);
                }
            });
            return;
        }

        lock (_dev.Gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            RunExecution(slots, symbols, selected);
            long waited = Stopwatch.GetTimestamp();
            Span<byte> count = stackalloc byte[4];
            foreach (var (symbol, slot) in _program.ProducedSymbols)
            {
                ReadOutput(_buffers[slot.Buffer], (ulong)slot.ByteOffset, count);
                parameters.Symbols[symbol] = Math.Clamp(BitConverter.ToInt32(count), 0, _options.Bound(symbol));
            }

            if (_program.ProducedSymbols.Count > 0)
            {
                _lastRunTimings = _lastRunTimings with { WaitMs = Stopwatch.GetElapsedTime(waited).TotalMilliseconds };
            }
        }
    }

    /// <inheritdoc />
    /// <remarks>
    /// True for sparse segments without data-dependent counts: the selected experts are written in (host copies of their bytes) and the
    /// launches recorded on a worker thread, so the caller computes the CPU's share of the pass meanwhile; the next call of the segment waits.
    /// </remarks>
    public bool ExecutesAsynchronously => _sparse is not null && _program.ProducedSymbols.Count == 0;

    // Writes the selected experts (sparse segments), the runtime scalars, then records and submits the launches; under the device's gate.
    private void RunExecution(uint[] slots, Dictionary<string, long> symbols, int[] selected)
    {
        if (_sparse is not null)
        {
            CopySelectedExperts(selected);
        }

        var rt = _buffers[_program.RuntimeBuffer];
        Write(rt, 0, System.Runtime.InteropServices.MemoryMarshal.AsBytes(slots.AsSpan(0, (int)Math.Min(64, rt.Size / 4))));
        Run(_program.Launches, new Bindings(symbols), readBack: s_readBackInRun);
    }

    // Waits for the execution a sparse segment runs on a worker thread (rethrowing its failure).
    private void WaitForPendingRun()
    {
        if (_pendingRun is { } pending)
        {
            _pendingRun = null;
            pending.GetAwaiter().GetResult();
        }
    }

    /// <inheritdoc />
    public void GetOutput(Value value, Span<byte> destination)
    {
        WaitForPendingRun();
        lock (_dev.Gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var r = _program.OutputRefs[value];
            ReadOutput(_buffers[r.Buffer], (ulong)r.ByteOffset, destination);
        }
    }

    /// <inheritdoc />
    public void ResetState()
    {
        WaitForPendingRun();
        lock (_dev.Gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            Run(_program.ResetLaunches, new Bindings(new Dictionary<string, long>()));
        }
    }

    // Adds the device sums of the matmul input statistics to their entries and zeroes them (MatMulInputStatistics.Flush, #2132).
    private void FlushInputStatistics()
    {
        lock (_dev.Gate)
        {
            if (_disposed)
            {
                return;
            }

            InputStatisticsReadback.AddTo(_program, (b, bytes) => Read(_buffers[b], 0, bytes), ZeroInputStatistics);
        }
    }

    private void ZeroInputStatistics(IReadOnlyList<BufferDecl> buffers)
    {
        foreach (var b in buffers)
        {
            var buffer = _buffers[b];
            _dev.Context.ClearBuffer(buffer.Handle, buffer.Offset, buffer.Size);
        }

        _dev.Context.Flush();
    }

    /// <summary>The slots, windows and argument layout of a launch (static: its pointers do not depend on the bindings).</summary>
    private LaunchPlan Plan(KernelLaunch launch)
    {
        var limits = _dev.Summary.Limits;
        ulong align = Math.Max(4u, limits.MinStorageBufferOffsetAlignment);
        int offsetBits = _dev.Code.BufferSlots > 8 ? 28 : 29;
        var order = new List<BufferDecl>();
        var lowest = new Dictionary<BufferDecl, long>();
        foreach (var p in launch.Args.OfType<PointerArg>())
        {
            if (!lowest.TryGetValue(p.Buffer, out long low))
            {
                order.Add(p.Buffer);
                lowest[p.Buffer] = p.ByteOffset;
            }
            else
            {
                lowest[p.Buffer] = Math.Min(low, p.ByteOffset);
            }
        }

        if (order.Count > _dev.Code.BufferSlots)
        {
            throw new NotSupportedException(string.Create(CultureInfo.InvariantCulture,
                $"{launch.Name}: {order.Count} buffers, more than the {_dev.Code.BufferSlots} storage buffer slots of this WebGPU device."));
        }

        var windows = new (ulong Offset, ulong Size)[order.Count];
        for (int i = 0; i < order.Count; i++)
        {
            var buffer = _buffers[order[i]];
            ulong start = (buffer.Offset + (ulong)lowest[order[i]]) / align * align;
            ulong size = Math.Min(buffer.BufferSize - start, Math.Min(limits.MaxStorageBufferBindingSize, 1UL << offsetBits));
            windows[i] = (start, size / 4 * 4);
        }

        // A launch addresses its buffers within the windows (pointers are a slot and an offset of SL_WG_OFFSET_BITS bits): where the
        // limits cut a window short of its buffer's end (a buffer past 2^28 / 2^29 bytes or maxStorageBufferBindingSize: a shared arena,
        // a large segment's activations), a range past the window would wrap or read out of bounds, so it fails here, naming the launch.
        // (Ranges may be larger than the memory: a sparse bank holds only the selected experts of its declared bytes.)
        foreach (var range in launch.Reads.Concat(launch.Writes))
        {
            int slot = order.IndexOf(range.Buffer);
            if (slot < 0)
            {
                continue;
            }

            var buffer = _buffers[range.Buffer];
            ulong windowEnd = windows[slot].Offset + windows[slot].Size;
            if (windowEnd < buffer.Offset + buffer.Size && buffer.Offset + (ulong)range.End > windowEnd)
            {
                throw new NotSupportedException(string.Create(CultureInfo.InvariantCulture,
                    $"{launch.Name}: bytes {range.Start}-{range.End} of {range.Buffer.Name} are beyond the {windows[slot].Size} bytes a WebGPU binding can address from its lowest pointer (byte {lowest[range.Buffer]}; at most maxStorageBufferBindingSize and 2^{offsetBits})."));
            }
        }

        int bytes = launch.Args.Count(a => a is PointerArg) * 8 + launch.Args.Count(a => a is not PointerArg) * 4;
        if (bytes > WgslGridFold.FirstWord)
        {
            throw new NotSupportedException(
                $"{launch.Name}: {bytes} bytes of arguments exceed the {WgslGridFold.FirstWord} bytes of a launch's parameters (the last {ParameterStride - WgslGridFold.FirstWord} of {ParameterStride} hold a folded grid).");
        }

        // Read-only: weights, and (#2460) every buffer the launch reads and does not write (the runtime scalars, which the host writes, also
        // without a read range; a pointer to a buffer with neither range stays read-write), unless another of its slots writes the same
        // WebGPU buffer (views of one memory): a dispatch may not bind one buffer both read-only and read-write.
        int[] handles = [.. order.Select(b => HandleId(_buffers[b]))];
        var written = launch.Writes.Select(w => HandleId(_buffers[w.Buffer])).ToHashSet();
        uint readOnly = 0;
        for (int i = 0; i < order.Count; i++)
        {
            if (order[i].Kind == BufferKind.Weight ? s_readOnlyWeights && !written.Contains(handles[i])
                : s_readOnlyValues && !written.Contains(handles[i]) && (order[i].Kind == BufferKind.Runtime || launch.Reads.Any(r => r.Buffer == order[i])))
            {
                readOnly |= 1u << i;
            }
        }

        int[] pointerSlots = s_constantSlots ? [.. launch.Args.OfType<PointerArg>().Select(p => order.IndexOf(p.Buffer))] : [];
        var (arguments, symbolWords) = StaticArguments(launch, order, [.. order.Select(b => _buffers[b].Offset)], windows);
        return new LaunchPlan(order, windows, readOnly, pointerSlots, arguments, symbolWords, handles);
    }

    // Records and submits the launches; `readBack` (an execution's) also copies the ranges read after the last execution into the
    // read-back buffer before the last submission (#2475).
    private void Run(IReadOnlyList<KernelLaunch> launches, Bindings bindings, bool readBack = false)
    {
        _readBackEpoch = -1;
        if (launches.Count == 0)
        {
            return;
        }

        var ctx = _dev.Context;
        bool timed = Profile && ctx.HasTimestamps;
        // The Vulkan provider's barrier batches (#2460): wgpu skips the barrier between two launches of a pass when they bind no buffer in
        // common other than read-only in both, so launches that are independent run together. Profiling times every launch in a pass of
        // its own and keeps the program order.
        // Host time of the run includes the variant selection and order (#2484).
        long started = Stopwatch.GetTimestamp();
        var ordered = Order(launches, bindings, s_reorder && !timed);
        int count = ordered.Count;
        if (count == 0)
        {
            return;
        }

        var selected = new (KernelLaunch Launch, KernelVariant Variant)[count];
        for (int i = 0; i < count; i++)
        {
            selected[i] = (ordered[i].Launch, ordered[i].Variant);
        }

        EnsureParameters(count);

        // The parameter buffer keeps its blocks between executions (its shadow copy says what it holds): only the blocks whose
        // arguments changed (symbols, a different launch at that place) are written.
        Span<byte> block = stackalloc byte[ParameterStride];
        int firstChanged = count, lastChanged = -1;
        uint maxGroups = _dev.Summary.Limits.MaxComputeWorkgroupsPerDimension;
        var grids = new (Grid Dispatch, bool Folded)[count];
        for (int i = 0; i < count; i++)
        {
            var (launch, variant) = selected[i];
            WriteArguments(_plans[launch], bindings, block);
            grids[i] = DispatchGrid(launch, variant.Grid(bindings), maxGroups, block);
            var held = _parameterShadow.AsSpan(i * ParameterStride, ParameterStride);
            if (!block.SequenceEqual(held))
            {
                block.CopyTo(held);
                firstChanged = Math.Min(firstChanged, i);
                lastChanged = i;
            }
        }

        if (lastChanged >= 0 && _parameterBufferRead)
        {
            ctx.WriteBuffer(_parameters, (ulong)(firstChanged * ParameterStride),
                _parameterShadow.AsSpan(firstChanged * ParameterStride, (lastChanged + 1 - firstChanged) * ParameterStride));
        }

        if (timed && _querySet == 0)
        {
            _querySet = ctx.CreateTimestampQuerySet(2 * ProfileChunk);
            _queryResolve = ctx.CreateBuffer(16 * ProfileChunk, WgpuBufferUsage.QueryResolve | WgpuBufferUsage.CopySrc);
        }

        _profileMs = 0;
        // Each execution starts a compute pass (the last one flushed), and so does every submission below.
        _passEpoch++;
        double piece = s_submitDispatches;
        int submitAt = s_submitDispatches > 0 ? NextSubmission(0, piece, count) : count;
        for (int i = 0; i < count; i++)
        {
            var (launch, variant) = selected[i];
            var (g, folded) = grids[i];
            var pipeline = PipelineFor(launch, variant, folded);
            bool foldedTransition = false;
            if (!timed && s_transitions && (i == 0 || ordered[i].BarrierBefore))
            {
                int end = i + 1;
                while (end < count && !ordered[end].BarrierBefore)
                {
                    end++;
                }

                if (end - i > 1 && TransitionsOf(ordered, i, end, m => PipelineFor(selected[m].Launch, selected[m].Variant, grids[m].Folded).ReadOnlySlots) > 0)
                {
                    if (s_foldTransitions && TransitionPipelineFor(launch, variant, folded, _transitions.Count) is { } withTransition)
                    {
                        // The launch binds the transition's buffers read-only too (#2641): wgpu's one barrier before it covers both.
                        pipeline = withTransition;
                        foldedTransition = true;
                        Track(_transitions, ReadOnly);
                    }
                    else
                    {
                        DispatchTransitions();
                    }
                }
            }

            Track(_plans[launch], pipeline.ReadOnlySlots);
            nint group = BindGroup(launch, pipeline, i, foldedTransition ? _transitions : null);
            if (timed)
            {
                int query = 2 * (i % ProfileChunk);
                ctx.DispatchTimed(pipeline.Pipeline, group, g.X, g.Y, g.Z, _querySet, (uint)query, Immediates(pipeline, i));
                if (query + 2 == 2 * ProfileChunk || i == count - 1)
                {
                    CollectProfile(selected.AsSpan(i - query / 2, query / 2 + 1));
                }
            }
            else
            {
                ctx.Dispatch(pipeline.Pipeline, group, g.X, g.Y, g.Z, Immediates(pipeline, i));
                if (i + 1 == submitAt && submitAt < count)
                {
                    // The GPU starts on the first launches while the rest are recorded.
                    ctx.Flush();
                    _passEpoch++;
                    piece *= s_submitGrowth;
                    submitAt = NextSubmission(submitAt, piece, count);
                }
            }
        }

        bool copied = readBack && RecordReadBacks();
        long recorded = Stopwatch.GetTimestamp();
        ctx.Flush();
        _readBackEpoch = copied ? ctx.WorkEpoch : -1;
        _lastRunTimings = new SegmentRunTimings(_profileMs, Stopwatch.GetElapsedTime(started, recorded).TotalMilliseconds,
            Stopwatch.GetElapsedTime(recorded).TotalMilliseconds, 0, false, false);
    }

    // The launch count after which the next piece of a run is submitted (#2461): `piece` launches after the last submission, or the end of
    // the run when less than half a piece would follow (a short last piece costs a submission and saves little recording time).
    internal static int NextSubmission(int submitted, double piece, int count)
    {
        long next = submitted + Math.Max(1, (long)Math.Round(piece));
        return next + piece / 2 >= count ? count : (int)next;
    }

    // The launch's pipeline for a variant, created on first use.
    private WebGpuPipeline PipelineFor(KernelLaunch launch, KernelVariant variant, bool folded)
    {
        if (!_pipelines.TryGetValue((launch, variant.Kernel, folded), out var pipeline))
        {
            var plan = _plans[launch];
            pipeline = _pipelines[(launch, variant.Kernel, folded)] = _dev.Pipeline(variant.Kernel, plan.ReadOnlySlots, plan.PointerSlots, folded, plan.Order.Count);
            if (pipeline.ImmediateBytes == 0 && !_parameterBufferRead)
            {
                // The first pipeline that reads the buffer: it takes everything the shadow holds (nothing is submitted before the
                // next flush, so this execution's launches see it).
                _parameterBufferRead = true;
                _dev.Context.WriteBuffer(_parameters, 0, _parameterShadow);
            }
        }

        return pipeline;
    }

    // The launch's pipeline with `count` transition bindings after its own slots (#2641), created on first use; null where the device can't
    // give it them (the kernel keeps every slot, or too few storage buffer slots).
    private WebGpuPipeline? TransitionPipelineFor(KernelLaunch launch, KernelVariant variant, bool folded, int count)
    {
        if (_transitionPipelines.TryGetValue((launch, variant.Kernel, folded, count), out var known))
        {
            return known;
        }

        var plan = _plans[launch];
        var pipeline = plan.Order.Count + count > _dev.Code.BufferSlots ? null
            : _dev.Pipeline(variant.Kernel, plan.ReadOnlySlots, plan.PointerSlots, folded, plan.Order.Count, count);
        if (pipeline is { TransitionBindings: 0 })
        {
            pipeline = null;
        }

        if (pipeline is not null && pipeline.ImmediateBytes == 0 && !_parameterBufferRead)
        {
            _parameterBufferRead = true;
            _dev.Context.WriteBuffer(_parameters, 0, _parameterShadow);
        }

        _transitionPipelines[(launch, variant.Kernel, folded, count)] = pipeline;
        return pipeline;
    }

    // The leading bytes of launch i's parameter block that its pipeline reads as immediate data (#2292), or none.
    private ReadOnlySpan<byte> Immediates(WebGpuPipeline pipeline, int i) =>
        pipeline.ImmediateBytes > 0 ? _parameterShadow.AsSpan(i * ParameterStride, (int)pipeline.ImmediateBytes) : default;

    // Reads the start / end times of the launches just dispatched (queries 0..2n) and adds them to ProfileData.
    private void CollectProfile(ReadOnlySpan<(KernelLaunch Launch, KernelVariant Variant)> launches)
    {
        uint queries = (uint)(2 * launches.Length);
        _dev.Context.ResolveQuerySet(_querySet, queries, _queryResolve);
        var times = new ulong[queries];
        Read(new WebGpuBuffer(_queryResolve, 16 * ProfileChunk), 0, System.Runtime.InteropServices.MemoryMarshal.AsBytes(times.AsSpan()));
        for (int i = 0; i < launches.Length; i++)
        {
            double ms = times[2 * i + 1] > times[2 * i] ? (times[2 * i + 1] - times[2 * i]) / 1e6 : 0;
            _profileMs += ms;
            string name = launches[i].Launch.Name;
            ProfileData[name] = ProfileData.TryGetValue(name, out var entry)
                ? (entry.Ms + ms, entry.Count + 1, Math.Min(entry.MinMs, ms))
                : (ms, 1, ms);
        }
    }

    // The grid to dispatch: the launch's own, or one folded (#2132, #2188; WgslGridFold) when a dimension has more than maxGroups
    // workgroups, with the fold words at the end of the launch's parameter block.
    private static (Grid Dispatch, bool Folded) DispatchGrid(KernelLaunch launch, Grid g, uint maxGroups, Span<byte> block)
    {
        if (g.X <= maxGroups && g.Y <= maxGroups && g.Z <= maxGroups)
        {
            return (g, false);
        }

        if (WgslGridFold.Split(g.X, g.Y, g.Z, maxGroups) is not var (width, height, depth))
        {
            throw new NotSupportedException(string.Create(CultureInfo.InvariantCulture,
                $"{launch.Name}: grid {g.X} x {g.Y} x {g.Z} has more workgroups than WebGPU's {maxGroups} per dimension can hold (or 2^32 - 1)."));
        }

        BitConverter.TryWriteBytes(block[WgslGridFold.FirstWord..], g.X);
        BitConverter.TryWriteBytes(block[(WgslGridFold.FirstWord + 4)..], g.Y);
        BitConverter.TryWriteBytes(block[(WgslGridFold.FirstWord + 8)..], g.Z);
        BitConverter.TryWriteBytes(block[(WgslGridFold.FirstWord + 12)..], width);
        BitConverter.TryWriteBytes(block[(WgslGridFold.FirstWord + 16)..], height);
        return (new Grid(width, height, depth), true);
    }

    // The launch's arguments: the static bytes of the plan with the symbol words filled in.
    private static void WriteArguments(LaunchPlan plan, Bindings bindings, Span<byte> block)
    {
        plan.Arguments.CopyTo(block);
        foreach (var (offset, symbol) in plan.SymbolWords)
        {
            BitConverter.TryWriteBytes(block[offset..], (uint)(bindings[symbol.Symbol] * symbol.Multiplier));
        }
    }

    // The argument bytes that do not depend on the bindings (pointers as slot and window offset, then the scalars) and where the
    // symbols go.
    private static (byte[] Arguments, (int Offset, SymbolArg Symbol)[] SymbolWords) StaticArguments(KernelLaunch launch, List<BufferDecl> order,
        ulong[] bases, (ulong Offset, ulong Size)[] windows)
    {
        var block = new byte[ParameterStride];
        var symbols = new List<(int, SymbolArg)>();
        int off = 0;
        foreach (var p in launch.Args.OfType<PointerArg>())
        {
            int slot = order.IndexOf(p.Buffer);
            BitConverter.TryWriteBytes(block.AsSpan(off), (uint)slot);
            BitConverter.TryWriteBytes(block.AsSpan(off + 4), (uint)(bases[slot] + (ulong)p.ByteOffset - windows[slot].Offset));
            off += 8;
        }

        foreach (var arg in launch.Args)
        {
            switch (arg)
            {
                case UIntArg u:
                    BitConverter.TryWriteBytes(block.AsSpan(off), u.Value);
                    break;
                case FloatArg f:
                    BitConverter.TryWriteBytes(block.AsSpan(off), f.Value);
                    break;
                case SymbolArg symbol:
                    symbols.Add((off, symbol));
                    break;
                default:
                    continue;
            }

            off += 4;
        }

        return (block, [.. symbols]);
    }

    // Bind groups depend on the launch's buffers, the pipeline's layout and the launch's place in the parameter buffer. Slots of the
    // layout beyond the launch's buffers (a kernel whose unused slots could not be removed, #2188) get dummy buffers.
    // A launch that starts a barrier batch binds the batch's transition handles read-only after its own (#2641).
    private nint BindGroup(KernelLaunch launch, WebGpuPipeline pipeline, int index, List<int>? transitions = null)
    {
        nint layout = pipeline.Layout;
        // With immediate data (#2292) the layout has no parameter binding, so one bind group serves the launch at every position.
        int first = pipeline.ImmediateBytes > 0 ? 1 : 0;
        if (first == 1)
        {
            index = -1;
        }

        string transitionKey = transitions is null ? "" : string.Join(',', transitions);
        if (_bindGroups.TryGetValue((launch, layout, index, transitionKey), out nint group))
        {
            return group;
        }

        var plan = _plans[launch];
        var entries = new WebGpuBinding[1 + pipeline.StorageBindings + pipeline.TransitionBindings - first];
        if (first == 0)
        {
            entries[0] = new WebGpuBinding(0, _parameters, (ulong)(index * ParameterStride), ParameterStride);
        }

        for (int slot = 0; slot < pipeline.StorageBindings; slot++)
        {
            if (slot < plan.Order.Count)
            {
                entries[1 + slot - first] = new WebGpuBinding((uint)(1 + slot), _buffers[plan.Order[slot]].Handle, plan.Windows[slot].Offset, plan.Windows[slot].Size);
            }
            else
            {
                if (_dummies[slot] == 0)
                {
                    _dummies[slot] = _dev.Context.CreateBuffer(256, WgpuBufferUsage.Storage);
                }

                entries[1 + slot - first] = new WebGpuBinding((uint)(1 + slot), _dummies[slot], 0, 256);
            }
        }

        ulong maxBinding = _dev.Summary.Limits.MaxStorageBufferBindingSize;
        for (int k = 0; k < pipeline.TransitionBindings; k++)
        {
            // Whole buffers as the transition dispatch binds them (wgpu tracks the buffer, not the range).
            var buffer = _handles[transitions![k]];
            uint binding = (uint)(1 + pipeline.StorageBindings + k);
            entries[binding - first] = new WebGpuBinding(binding, buffer.Handle, 0, Math.Min(buffer.BufferSize, maxBinding) / 4 * 4);
        }

        group = _dev.Context.CreateBindGroup(layout, entries);
        _bindGroups[(launch, layout, index, transitionKey)] = group;
        return group;
    }

    // The parameter buffer holds one block per launch of the largest run; growing it drops the bind groups that point into it.
    private void EnsureParameters(int launches)
    {
        if (launches <= _parameterLaunches)
        {
            return;
        }

        _dev.Context.Flush();
        ReleaseBindGroups();
        if (_parameters != 0)
        {
            _dev.Context.ReleaseBuffer(_parameters);
        }

        _parameterLaunches = Math.Max(launches, _program.Launches.Count);
        _parameters = _dev.Context.CreateBuffer((ulong)(_parameterLaunches * ParameterStride), WgpuBufferUsage.Storage | WgpuBufferUsage.CopyDst);
        _parameterShadow = new byte[_parameterLaunches * ParameterStride];
        _dev.Context.WriteBuffer(_parameters, 0, _parameterShadow);
    }

    // The weights the segment keeps: streamed weights and sparse banks are written in at every execution.
    private void UploadWeights()
    {
        var weights = _program.Buffers.Where(b => b.Kind == BufferKind.Weight && !_streamedWeights.Contains(b) && _sparseWeights.TrueForAll(w => w.Buffer != b)).ToList();
        var progress = new LoadProgressCounter(_options.Progress, LoadStage.Uploading, weights.Sum(b => b.Bytes), _dev.Info.Name);
        foreach (var b in weights)
        {
            _options.CancellationToken.ThrowIfCancellationRequested();
            CopyWeight(b);
            progress.Add(b.Bytes);
        }

        SubmitWrites();
        progress.Complete();
    }

    // Writes a weight into its buffer (repacked where its layout says so), a chunk at a time, each under the device's gate.
    private void CopyWeight(BufferDecl b)
    {
        long total = b.Weight?.ByteSize ?? b.InitialData?.Length ?? 0;
        var source = b.Weight?.Source;
        nint pointer = source?.TryGetPointer() ?? 0;
        if (b.Repack == WeightRepack.None && pointer != 0 && b.InitialData is null)
        {
            WriteHost(_buffers[b], 0, pointer, total);
            return;
        }

        long rowBytes = b.Repack != WeightRepack.None ? WeightRepacker.RowBytes(b.Repack, b.RepackRowElements) : 1;
        long chunkBytes = Math.Max(rowBytes, UploadChunkBytes - UploadChunkBytes % rowBytes);
        for (long done = 0; done < total; done += chunkBytes)
        {
            long chunk = Math.Min(chunkBytes, total - done);
            long deviceStart = WeightCopier.DeviceBytes(b, done);
            long deviceBytes = WeightCopier.DeviceBytes(b, done + chunk) - deviceStart;
            byte[] staging = ArrayPool<byte>.Shared.Rent((int)deviceBytes + 8);
            try
            {
                unsafe
                {
                    fixed (byte* destination = staging)
                    {
                        WeightCopier.CopyChunk(b, source, pointer, done, chunk, destination, rowBytes);
                    }
                }

                lock (_dev.Gate)
                {
                    Write(_buffers[b], (ulong)deviceStart, staging.AsSpan(0, (int)deviceBytes));
                    CountWrite(deviceBytes);
                }
            }
            finally
            {
                ArrayPool<byte>.Shared.Return(staging);
            }
        }
    }

    // Writes host bytes into a buffer, a chunk at a time, each under the device's gate (a queue write copies the bytes before it returns).
    private unsafe void WriteHost(WebGpuBuffer buffer, ulong offset, nint source, long bytes)
    {
        for (long done = 0; done < bytes; done += UploadChunkBytes)
        {
            int chunk = (int)Math.Min(UploadChunkBytes, bytes - done);
            lock (_dev.Gate)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                Write(buffer, offset + (ulong)done, new ReadOnlySpan<byte>((byte*)source + done, chunk));
                CountWrite(chunk);
            }
        }
    }

    // Submits the queue writes every SubmitWriteBytes, so their staging memory does not pile up over gigabytes of streamed weights.
    private void CountWrite(long bytes)
    {
        _unsubmittedWrites += bytes;
        if (_unsubmittedWrites >= SubmitWriteBytes)
        {
            SubmitWrites();
        }
    }

    private void SubmitWrites()
    {
        lock (_dev.Gate)
        {
            _dev.Context.SubmitWrites();
            _unsubmittedWrites = 0;
        }
    }

    /// <summary>Takes the buffer of <paramref name="b"/> from the arena <paramref name="key"/> of <paramref name="scope"/> on the device; returns the bytes newly allocated.</summary>
    private long ShareArena(object scope, string key, ulong size, BufferDecl b)
    {
        var arenas = _dev.SharedArenas.GetOrCreateValue(scope);
        SharedArena<WebGpuBuffer>? arena;
        lock (arenas)
        {
            if (!arenas.TryGetValue(key, out arena))
            {
                arenas[key] = arena = new SharedArena<WebGpuBuffer>();
            }
        }

        var ctx = _dev.Context;
        var shared = arena.Acquire((long)size, n => new WebGpuBuffer(ctx.CreateBuffer((ulong)n, WgpuBufferUsage.Storage | WgpuBufferUsage.CopyDst | WgpuBufferUsage.CopySrc), (ulong)n),
            buffer => ctx.ReleaseBuffer(buffer.Handle), out bool allocated);
        _sharedArenas[b] = shared;
        _buffers[b] = shared.Buffer;
        return allocated ? (long)size : 0;
    }

    /// <summary>
    /// Allocates a weight buffer of a sparse segment: an expert bank holds <see cref="CompileOptions.SparseExpertSlots"/> experts (shared with
    /// the model's other sparse segments on the device, by bank ordinal); a gathered per-expert table keeps all its rows, zeroed once: gathers
    /// clamp the ids to the table, so the ids of -1 (no expert) read the rows past the slots, which stay zero. Returns the bytes newly allocated.
    /// </summary>
    /// <exception cref="NotSupportedException">The weight is repacked or its experts are not in host memory.</exception>
    private long AllocateSparseWeight(BufferDecl b, SparseExpertLayout sparse, object scope)
    {
        if (b.Repack != WeightRepack.None || b.InitialData is not null || b.Bytes % sparse.Experts != 0 || b.Bytes != b.Weight!.ByteSize
            || !WeightSourceMemory.HasPartPointers(b.Weight.Source, sparse.Experts))
        {
            throw new NotSupportedException($"Sparse expert streaming: {b.Name} is repacked or not memory-mapped.");
        }

        long expertBytes = b.Bytes / sparse.Experts;
        bool table = sparse.Tables.Contains(b.Weight);
        ulong size = AlignUp((ulong)Math.Max(16, table ? b.Bytes : _options.SparseExpertSlots * expertBytes), 4);
        long added = ShareArena(scope, "sparse:" + _sparseWeights.Count, size, b);
        _sparseWeights.Add((b, expertBytes));
        if (table && added > 0)
        {
            _dev.Context.ClearBuffer(_buffers[b].Handle, _buffers[b].Offset, size);
        }

        return added;
    }

    /// <summary>
    /// Writes experts [<paramref name="first"/>, + <paramref name="count"/>) of an expert bank of <paramref name="experts"/> experts to
    /// <paramref name="destinationOffset"/> of its buffer: one range of a mapped bank, or each expert's rows of a piece of rows of every expert
    /// (#768, <see cref="WeightSourceMemory.PartPointer"/>) from where they lie in the bank.
    /// </summary>
    private void CopyExperts(BufferDecl b, int experts, int first, int count, ulong destinationOffset)
    {
        long expertBytes = b.Bytes / experts;
        var source = b.Weight!.Source;
        nint pointer = source.TryGetPointer();
        if (pointer != 0)
        {
            WriteHost(_buffers[b], destinationOffset, pointer + (nint)(first * expertBytes), count * expertBytes);
            return;
        }

        for (int e = 0; e < count; e++)
        {
            WriteHost(_buffers[b], destinationOffset + (ulong)(e * expertBytes), WeightSourceMemory.PartPointer(source, first + e, experts), expertBytes);
        }
    }

    /// <summary>Writes the <paramref name="selected"/> experts of every sparse bank and table into their slots (runs of consecutive experts in one write).</summary>
    private void CopySelectedExperts(int[] selected)
    {
        foreach (var (b, expertBytes) in _sparseWeights)
        {
            int experts = (int)(b.Bytes / expertBytes);
            for (int slot = 0; slot < selected.Length; slot++)
            {
                int run = 1;
                while (slot + run < selected.Length && selected[slot + run] == selected[slot] + run)
                {
                    run++;
                }

                CopyExperts(b, experts, selected[slot], run, (ulong)(slot * expertBytes));
                slot += run - 1;
            }
        }
    }

    /// <inheritdoc />
    /// <remarks>
    /// The writes run on a worker thread (<see cref="WebGpuDevice.QueueCopy"/>, after the device's earlier copies), while the caller runs the
    /// segment before this one (each chunk takes the device's gate, so they interleave with that segment's executions); experts on disk are
    /// written on the calling thread.
    /// </remarks>
    public void BeginStreaming()
    {
        if (_streamedWeights.Count > 0 && _streaming is null && !WeightsResident)
        {
            CopyDiskExperts([], selected: false);
            _streaming = OnlyDiskBanks ? Task.CompletedTask : _dev.QueueCopy(() => CopyStreamedWeights(null));
        }
    }

    /// <summary>Whether every streamed weight is an expert bank on disk.</summary>
    private bool OnlyDiskBanks => _streamedWeights.Count == _streamedDisk.Count;

    /// <inheritdoc />
    /// <remarks>True when an expert bank of the streamed weights has a host address per expert or is on disk (its experts are written apart).</remarks>
    public bool StreamsSelectedExperts => _sparse is null && (_streamedBanks.Count > 0 || _streamedDisk.Count > 0);

    /// <inheritdoc />
    public void BeginStreaming(ReadOnlySpan<int> expertIds)
    {
        if (!StreamsSelectedExperts || _streaming is not null || WeightsResident)
        {
            BeginStreaming();
            return;
        }

        CopyDiskExperts(expertIds, selected: true);
        if (OnlyDiskBanks)
        {
            _streaming = Task.CompletedTask;
            return;
        }

        var used = new bool[_streamedBanks.Values.DefaultIfEmpty(0).Max()];
        foreach (int id in expertIds)
        {
            if ((uint)id < (uint)used.Length)
            {
                used[id] = true;
            }
        }

        _streaming = _dev.QueueCopy(() => CopyStreamedWeights(used));
    }

    /// <inheritdoc />
    /// <remarks>
    /// False also drops a copy <see cref="BeginStreaming()"/> started that no execution consumed (waiting for it first): the memory has been
    /// overwritten since, so the next <see cref="BeginStreaming()"/> copies again.
    /// </remarks>
    public bool WeightsResident
    {
        get => _weightsResident;
        set
        {
            _weightsResident = value;
            if (!value && _streaming is { } stale)
            {
                _streaming = null;
                stale.GetAwaiter().GetResult();
            }
        }
    }

    /// <summary>Waits for the copy <see cref="BeginStreaming()"/> started, or copies the streamed weights now unless they are <see cref="WeightsResident"/>.</summary>
    private void StreamWeights()
    {
        var streaming = _streaming;
        _streaming = null;
        if (streaming is null && WeightsResident)
        {
            return;
        }

        if (streaming is null)
        {
            CopyDiskExperts([], selected: false);
            _dev.WaitForCopies();
            CopyStreamedWeights(null);
        }
        else
        {
            streaming.GetAwaiter().GetResult();
        }
    }

    /// <summary>
    /// Writes the streamed weights that are not on disk into their shared buffers: with <paramref name="usedExperts"/>, of the expert banks
    /// (<see cref="_streamedBanks"/>) only the experts it marks, in runs of consecutive experts at their places in the bank.
    /// </summary>
    private void CopyStreamedWeights(bool[]? usedExperts)
    {
        long total = 0;
        var timer = Stopwatch.StartNew();
        foreach (var buffer in _streamedWeights)
        {
            if (_streamedDisk.Exists(d => d.Buffer == buffer))
            {
                continue;
            }

            if (usedExperts is null || !_streamedBanks.TryGetValue(buffer, out int experts))
            {
                CopyWeight(buffer);
                total += buffer.Bytes;
                continue;
            }

            long expertBytes = buffer.Bytes / experts;
            for (int e = 0; e < experts; e++)
            {
                int run = 0;
                while (e + run < experts && run + e < usedExperts.Length && usedExperts[e + run])
                {
                    run++;
                }

                if (run > 0)
                {
                    CopyExperts(buffer, experts, e, run, (ulong)(e * expertBytes));
                    total += run * expertBytes;
                    e += run;
                }
            }
        }

        SubmitWrites();
        if (_options.EffectiveTimingLog is { } timingLog)
        {
            string selected = usedExperts is null ? "" : $", {usedExperts.Count(u => u)} experts of {usedExperts.Length} selected";
            timingLog(string.Create(CultureInfo.InvariantCulture, $"[stream] segment {Segment.Index}: {total / 1e9:F2} GB in {timer.Elapsed.TotalMilliseconds:F1} ms{selected}"));
        }
    }

    /// <summary>Fills the banks on disk (<see cref="_streamedDisk"/>) with the experts a pass selects from the expert cache's slots (<see cref="StreamedDiskBanks.Fill"/>).</summary>
    private void CopyDiskExperts(ReadOnlySpan<int> expertIds, bool selected)
    {
        if (_streamedDisk.Count == 0)
        {
            return;
        }

        // Copies queued before into the same memory go first.
        _dev.WaitForCopies();
        var timer = Stopwatch.StartNew();
        long bytes = 0;
        var (_, mostExperts) = StreamedDiskBanks.Fill(_options.DiskExperts!, _streamedDisk, expertIds, selected, (bank, experts) => bytes += CopyDiskChunk(bank, experts));
        if (_options.EffectiveTimingLog is { } timingLog)
        {
            timingLog(string.Create(CultureInfo.InvariantCulture, $"[stream] segment {Segment.Index}: {bytes / 1e9:F2} GB in {timer.Elapsed.TotalMilliseconds:F1} ms, "
                + $"{mostExperts} experts of {_streamedDisk.Max(b => b.Tensor.Experts)}, {_streamedDisk.Count} banks from the expert cache"));
        }
    }

    /// <summary>
    /// Writes <paramref name="experts"/> of a bank on disk from their cache slots (<see cref="StreamedDiskBank{TBuffer}.Slots"/>, held by the
    /// caller) to their places in the bank; returns the bytes. The queue writes have copied the slots when it returns.
    /// </summary>
    private long CopyDiskChunk(StreamedDiskBank<BufferDecl> bank, int[] experts)
    {
        long expertBytes = bank.Buffer.Bytes / bank.Tensor.Experts;
        foreach (int e in experts)
        {
            WriteHost(_buffers[bank.Buffer], (ulong)(e * expertBytes), bank.Slots[e], expertBytes);
        }

        return experts.Length * expertBytes;
    }

    /// <inheritdoc />
    /// <remarks>
    /// WebGPU buffers have no device addresses: the start is the device's address for the bank's buffer (<see cref="WebGpuDevice.AddressOf"/>).
    /// The streamed compilations of a graph share one buffer per weight rank, so two layers' banks of the same rank start at the same address
    /// and those of different ranks never overlap.
    /// </remarks>
    public IReadOnlyList<(ulong Start, long ExpertBytes)> DiskBankRanges => _streamedDisk.Count > 0 && OnlyDiskBanks
        ? [.. _streamedDisk.Select(d => (_dev.AddressOf(_buffers[d.Buffer].Handle), d.Buffer.Bytes / d.Tensor.Experts))]
        : [];

    /// <inheritdoc />
    public int DiskBankExperts => _streamedDisk.Count > 0 ? _streamedDisk[0].Tensor.Experts : 0;

    /// <inheritdoc />
    /// <remarks>Bank by bank, a chunk of the cache at a time (<see cref="ExpertStore.ChunkExperts"/>), each chunk held while it is written.</remarks>
    public unsafe void FillDiskExperts(ReadOnlySpan<int> experts)
    {
        var store = _options.DiskExperts!;
        int[] all = experts.ToArray();
        _dev.WaitForCopies();
        foreach (var bank in _streamedDisk)
        {
            int chunk = store.ChunkExperts(bank.Tensor);
            for (int c = 0; c < all.Length; c += chunk)
            {
                int[] part = all[c..Math.Min(all.Length, c + chunk)];
                fixed (nint* pointers = bank.Slots)
                {
                    store.Acquire(bank.Tensor, null, part, (byte**)pointers, null, prefetchLayer: false);
                }

                try
                {
                    CopyDiskChunk(bank, part);
                }
                finally
                {
                    store.Release(bank.Tensor, null, part);
                }
            }
        }
    }

    // WebGPU writes and copies whole words: an unaligned range is widened to its words (the bytes around it read back first).
    private void Write(WebGpuBuffer buffer, ulong offset, ReadOnlySpan<byte> data)
    {
        if (data.IsEmpty)
        {
            return;
        }

        ulong start = offset / 4 * 4;
        ulong end = Math.Min(buffer.Size, AlignUp(offset + (ulong)data.Length, 4));
        if (start == offset && end == offset + (ulong)data.Length)
        {
            _dev.Context.WriteBuffer(buffer.Handle, buffer.Offset + offset, data);
            return;
        }

        var words = new byte[end - start];
        _dev.Context.ReadBuffer(buffer.Handle, buffer.Offset + start, words);
        data.CopyTo(words.AsSpan((int)(offset - start)));
        _dev.Context.WriteBuffer(buffer.Handle, buffer.Offset + start, words);
    }

    private void Read(WebGpuBuffer buffer, ulong offset, Span<byte> destination)
    {
        if (destination.IsEmpty)
        {
            return;
        }

        ulong start = offset / 4 * 4;
        ulong end = Math.Min(buffer.Size, AlignUp(offset + (ulong)destination.Length, 4));
        if (start == offset && end == offset + (ulong)destination.Length)
        {
            _dev.Context.ReadBuffer(buffer.Handle, buffer.Offset + offset, destination);
            return;
        }

        var words = new byte[end - start];
        _dev.Context.ReadBuffer(buffer.Handle, buffer.Offset + start, words);
        words.AsSpan((int)(offset - start), destination.Length).CopyTo(destination);
    }

    // Reads an output or a produced symbol after an execution (#2475): from the read-back buffer when the execution copied the range there
    // and nothing that can change a buffer was recorded since, otherwise with a submission of its own. Either way the range is copied
    // ahead at the end of the next execution, at the size read now.
    private void ReadOutput(WebGpuBuffer buffer, ulong offset, Span<byte> destination)
    {
        if (destination.IsEmpty)
        {
            return;
        }

        ulong start = offset / 4 * 4;
        ulong end = Math.Min(buffer.Size, AlignUp(offset + (ulong)destination.Length, 4));
        ulong at = buffer.Offset + start, length = end - start;
        var range = _readBacks.Find(r => r.Handle == buffer.Handle && r.Start == at);
        if (range is not null && range.Copied >= length && _readBackEpoch >= 0 && _readBackEpoch == _dev.Context.WorkEpoch)
        {
            if (start == offset && length == (ulong)destination.Length)
            {
                _dev.Context.ReadMapped(_readBackBuffer, range.StagingOffset, destination);
            }
            else
            {
                var words = new byte[length];
                _dev.Context.ReadMapped(_readBackBuffer, range.StagingOffset, words);
                words.AsSpan((int)(offset - start), destination.Length).CopyTo(destination);
            }
        }
        else
        {
            Read(buffer, offset, destination);
        }

        if (!s_readBackInRun || length > MaxReadBackBytes)
        {
            return;
        }

        if (range is null)
        {
            range = new ReadBackRange(buffer.Handle, at);
            _readBacks.Add(range);
        }

        range.Length = length;
        range.Read = true;
    }

    // Copies the ranges read since the last execution into the read-back buffer (in the open command batch) and drops the others; false
    // when there are none.
    private bool RecordReadBacks()
    {
        _readBacks.RemoveAll(r => !r.Read);
        if (_readBacks.Count == 0)
        {
            return false;
        }

        ulong total = 0;
        foreach (var range in _readBacks)
        {
            range.StagingOffset = total;
            total = AlignUp(total + range.Length, ReadBackAlignment);
        }

        var ctx = _dev.Context;
        if (_readBackSize < total)
        {
            if (_readBackBuffer != 0)
            {
                ctx.ReleaseBuffer(_readBackBuffer);
            }

            _readBackBuffer = 0;
            _readBackBuffer = ctx.CreateBuffer(total, WgpuBufferUsage.MapRead | WgpuBufferUsage.CopyDst);
            _readBackSize = total;
        }

        foreach (var range in _readBacks)
        {
            ctx.CopyBuffer(range.Handle, range.Start, _readBackBuffer, range.StagingOffset, range.Length);
            range.Copied = range.Length;
            range.Read = false;
        }

        return true;
    }

    private static ulong AlignUp(ulong value, ulong alignment) => (value + alignment - 1) / alignment * alignment;

    private void ReleaseBindGroups()
    {
        foreach (nint group in _bindGroups.Values.Concat(_transitionGroups.Values))
        {
            _dev.Context.ReleaseBindGroup(group);
        }

        _bindGroups.Clear();
        _transitionGroups.Clear();
    }

    /// <inheritdoc />
    public void Dispose()
    {
        // Work on worker threads takes the gate: wait for it outside (its failure no longer matters).
        foreach (var task in new[] { _pendingRun, _streaming })
        {
            try
            {
                task?.GetAwaiter().GetResult();
            }
            catch (Exception)
            {
                // Disposing anyway.
            }
        }

        _pendingRun = null;
        _streaming = null;
        lock (_dev.Gate)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            _inputStatistics?.Dispose();
            try
            {
                _dev.Context.Synchronize();
            }
            catch (WebGpuException)
            {
                // A lost device has nothing left to wait for.
            }

            ReleaseBindGroups();
            foreach (var (b, buffer) in _buffers)
            {
                if (!_borrowed.Contains(b) && !_sharedArenas.ContainsKey(b) && (b.Kind != BufferKind.State || b.State is null || _options.StateScope is null))
                {
                    _dev.Context.ReleaseBuffer(buffer.Handle);
                }
            }

            foreach (var shared in _sharedArenas.Values)
            {
                shared.Release();
            }

            foreach (nint dummy in _dummies.Where(d => d != 0))
            {
                _dev.Context.ReleaseBuffer(dummy);
            }

            if (_parameters != 0)
            {
                _dev.Context.ReleaseBuffer(_parameters);
            }

            if (_readBackBuffer != 0)
            {
                _dev.Context.ReleaseBuffer(_readBackBuffer);
            }

            if (_querySet != 0)
            {
                _dev.Context.ReleaseQuerySet(_querySet);
                _dev.Context.ReleaseBuffer(_queryResolve);
            }
        }
    }
}
