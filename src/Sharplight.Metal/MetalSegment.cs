using System.Diagnostics;
using Sharplight.Graph;
using Sharplight.Metal.Interop;
using Sharplight.Runtime;
using Sharplight.Shaders.Lowering;

namespace Sharplight.Metal;

/// <summary>
/// A compiled segment on a Metal device: owns the shared-storage buffers of its <see cref="KernelProgram"/> and encodes its launches
/// into a command buffer per execution, from a recording per distinct binding of the symbolic dimensions (pipelines, arguments, grids
/// and barrier placement resolved once). On unified memory there is no staging: inputs, runtime scalars and weights are written into
/// the buffers the kernels read, and outputs are read from the buffers they write. With <see cref="CompileOptions.StreamWeights"/> the
/// weights live in memory the graph's streamed segments share and are copied in (by the CPU) before an execution.
/// </summary>
internal sealed unsafe class MetalSegment : IStreamedSegment, IPartialOutputSegment, IDeviceForwardingSegment, IDeviceInputCopySegment, IProfiledSegment
{
    /// <summary>Most steps kept recorded per segment (one per distinct symbol binding).</summary>
    private const int MaxRecordings = 64;

    /// <summary>Most launches encoded into one command buffer; longer steps are committed as several command buffers in order.</summary>
    private const int MaxLaunchesPerCommandBuffer = 8192;

    /// <summary>
    /// Launches of a step's first command buffer, committed before the rest is encoded so that the GPU starts while the CPU encodes
    /// (steps of more than twice as many launches, not with <c>SHARPLIGHT_MTL_ASYNC=0</c>; as llama.cpp's Metal backend commits its
    /// first nodes at once).
    /// </summary>
    private const int FirstCommandBufferLaunches = 64;

    /// <summary>Bytes of weight data copied per call (rows of repacked weights stay whole).</summary>
    private const long WeightChunkBytes = 256L << 20;

    private readonly MetalDevice _dev;
    private readonly KernelProgram _program;
    private readonly CompileOptions _options;
    private readonly Dictionary<BufferDecl, MetalBuffer> _alloc = [];
    /// <summary>Weight buffers held through <see cref="CompileOptions.SharedWeights"/> (their buffers are freed by the lease).</summary>
    private readonly Dictionary<BufferDecl, SharedWeightLease<MetalBuffer>> _leases = [];
    /// <summary>The run of the mapped file each weight used in place belongs to (<see cref="MappedWeightRuns.Plan"/>); the others are copied.</summary>
    private Dictionary<BufferDecl, (nint Start, long Bytes)> _wrapRuns = [];
    /// <summary>The distinct runs of <see cref="_wrapRuns"/> per mapping (sorted by start), which the mapping's prefault keeps locked (#1052).</summary>
    private Dictionary<nint, List<(nint Start, long Bytes)>>? _wrapRunsByMapping;
    /// <summary>The ranges the prefault locked during this segment's allocation, unlocked once the residency set is committed.</summary>
    private readonly List<(nint Start, long Bytes)> _prefaultLocks = [];
    /// <summary>State buffers another segment of the same graph allocated (and frees).</summary>
    private readonly HashSet<BufferDecl> _borrowedStates = [];
    /// <summary>Inputs copied from an earlier segment's output buffer instead of from <see cref="SetInput"/> (<see cref="TryForwardFrom"/>).</summary>
    private readonly Dictionary<BufferDecl, (MetalBuffer Source, long SourceOffset, MetalSegment Owner)> _forwarded = [];
    /// <summary>The input and output buffers that live in the memory of <see cref="CompileOptions.SegmentIo"/>, with their offsets there.</summary>
    private readonly IReadOnlyDictionary<BufferDecl, (long Offset, bool HostInput)> _segmentIo;
    private readonly Dictionary<string, MetalRecordedLaunch[]> _recorded = [];
    private readonly Queue<string> _recordOrder = new();
    /// <summary>With <see cref="CompileOptions.StreamWeights"/>: the weight buffers, copied in at every execution (see <see cref="StreamWeights"/>).</summary>
    private readonly List<BufferDecl> _streamedWeights = [];
    /// <summary>The expert banks of the streamed weights stored as is (experts copied apart by <see cref="BeginStreaming(ReadOnlySpan{int})"/>) and their experts.</summary>
    private readonly Dictionary<BufferDecl, int> _streamedBanks = [];
    /// <summary>
    /// Buffers held in a <see cref="SharedArena{T}"/> of the device (the streamed weights, the values in the memory of
    /// <see cref="CompileOptions.SegmentIo"/>), released instead of freed.
    /// </summary>
    private readonly Dictionary<BufferDecl, SharedArenaBuffer<MetalBuffer>> _sharedArenas = [];
    /// <summary>The copy of the streamed weights that <see cref="BeginStreaming()"/> started on a worker thread, until an execution waits for it.</summary>
    private Task? _streaming;
    private bool _weightsResident;
    /// <summary>Every buffer the kernels may address, made resident for each encoder (pointer arguments are indirect references).</summary>
    private nint[] _resources = [];
    /// <summary>The committed, not yet waited for work of this segment's graph (see <see cref="MetalDevice.PendingWork"/>).</summary>
    private readonly MetalPendingWork _pending;
    /// <summary>The command queue of the segment's model (<see cref="MetalDevice.AcquireQueue"/>; 0 until acquired).</summary>
    private nint _queue;
    /// <summary>Orders the command buffers of one execution (<c>MTLFence</c>): buffers are untracked, so Metal does not order them.</summary>
    private nint _fence;
    private double _lastGpuMs;
    private SegmentRunTimings _lastRunTimings;
    private bool _disposed;

    internal MetalSegment(MetalDevice dev, GraphSegment segment, KernelProgram program, CompileOptions options)
    {
        _dev = dev;
        _program = program;
        _options = options;
        Segment = segment;
        _segmentIo = SegmentIoBuffers.Of(program, segment, options);
        _pending = options.StateScope is { } pendingScope ? dev.PendingWork.GetValue(pendingScope, _ => new MetalPendingWork()) : new MetalPendingWork();
        try
        {
            _queue = dev.AcquireQueue(options.SharedWeights);
            _fence = ObjCRuntime.Send(dev.Properties.Handle, Selectors.NewFence);
            if (_fence == 0)
            {
                throw new InvalidOperationException($"Metal device {dev.Info.Name}: no fence.");
            }

            if (options.StreamWeights && options.SparseExpertSlots > 0)
            {
                throw new NotSupportedException("Metal does not compile sparse expert segments (CompileOptions.SparseExpertSlots).");
            }

            long bytes = 0;
            // Streamed weights (with a state scope) are copied into shared memory at every execution, never wrapped.
            if (!options.StreamWeights || options.StateScope is null)
            {
                _wrapRuns = MappedWeightRuns.Plan(program.Buffers, dev.LargestWeightBuffer);
            }

            IReadOnlyDictionary<Models.WeightInfo, int>? banks = null;
            foreach (var b in program.Buffers)
            {
                // Streamed weights: the streamed segments of one graph on this device share the memory, by weight ordinal.
                if (b.Kind == BufferKind.Weight && options.StreamWeights && options.StateScope is { } streamScope)
                {
                    bytes += ShareArena(streamScope, $"stream{options.StreamBuffer}:" + _streamedWeights.Count, b, Math.Max(16, b.Bytes), $"streamed weight buffer {b.Name}");
                    _streamedWeights.Add(b);
                    banks ??= StreamedExpertBanks.Of(segment);
                    // Constants baked into the graph (InitialData) have no WeightInfo.
                    if (b.Weight is { } streamed && banks.TryGetValue(streamed, out int experts) && b.Repack == WeightRepack.None && b.InitialData is null
                        && b.Bytes == streamed.ByteSize && b.Bytes % experts == 0 && Models.WeightSourceMemory.HasPartPointers(streamed.Source, experts))
                    {
                        _streamedBanks[b] = experts;
                    }

                    continue;
                }

                bytes += AllocateBuffer(b);
            }

            DeviceMemoryBytes = bytes;
            _resources = [.. _alloc.Values.Select(a => a.Handle).Distinct()];
            ReleaseCopiedSourceLocks(segment.Index);
            if (_prefaultLocks.Count > 0)
            {
                // The wrapped ranges are wired once the set is resident; the prefault's locks only kept them in memory until then (#1052).
                dev.Residency?.CommitPending();
                MappedFilePrefault.Unlock(_prefaultLocks);
            }

            var uploadTimer = Stopwatch.StartNew();
            if (_streamedWeights.Count == 0)
            {
                UploadWeights();
            }

            if (DiagnosticSwitches.TimingLog(options) is { } timingLog)
            {
                timingLog($"[load] upload segment {segment.Index}: {uploadTimer.ElapsedMilliseconds} ms, {program.Buffers.Where(b => b.Kind == BufferKind.Weight).Sum(b => b.Bytes) / 1e9:F2} GB");
            }

            KernelLaunch.WaitForKernels(program.ResetLaunches, options.CancellationToken);
            RunLaunches(program.ResetLaunches);
            if (program.InputStatistics.Count > 0)
            {
                ZeroInputStatistics([.. program.InputStatistics.Select(st => st.Buffer)]);
                _inputStatistics = InputStatisticsReadback.Register(program, FlushInputStatistics);
            }
        }
        catch
        {
            MappedFilePrefault.Unlock(_prefaultLocks);
            Dispose();
            throw;
        }
    }

    /// <summary>The registration of the segment's input statistics with their collector (<see cref="KernelProgram.InputStatistics"/>), or null.</summary>
    private IDisposable? _inputStatistics;

    /// <summary>
    /// Adds the device sums of the input statistics to their entries and zeroes them (<see cref="Runtime.MatMulInputStatistics.Flush"/>).
    /// The buffers are in shared storage, so the sums are read in place once the pending execution is done.
    /// </summary>
    private void FlushInputStatistics()
    {
        if (_disposed)
        {
            return;
        }

        _pending.Wait();
        FlushInputStatisticsNow();
    }

    private void FlushInputStatisticsNow()
    {
        InputStatisticsReadback.AddTo(_program, (b, bytes) => new ReadOnlySpan<byte>(_alloc[b].Contents, bytes.Length).CopyTo(bytes), ZeroInputStatistics);
    }

    private void ZeroInputStatistics(IReadOnlyList<BufferDecl> buffers)
    {
        foreach (var b in buffers)
        {
            new Span<byte>(_alloc[b].Contents, checked((int)b.Bytes)).Clear();
        }
    }

    /// <inheritdoc />
    public GraphSegment Segment { get; }

    /// <summary>The name of the device the segment runs on (in errors).</summary>
    internal string DeviceName => _dev.Info.Name;

    /// <summary>The device the segment runs on.</summary>
    internal IComputeDevice Device => _dev;

    /// <inheritdoc />
    public long DeviceMemoryBytes { get; }

    /// <summary>GPU time (first to last command) of the most recent <see cref="Execute(RunParameters)"/>, in ms. Waits for the execution.</summary>
    public double LastGpuMs
    {
        get
        {
            _pending.Wait();
            return _lastGpuMs;
        }
    }

    /// <inheritdoc />
    /// <remarks>Waits for the execution.</remarks>
    public SegmentRunTimings LastRunTimings
    {
        get
        {
            _pending.Wait();
            return _lastRunTimings;
        }
    }

    /// <inheritdoc />
    public bool RecordsShapes => true;

    /// <inheritdoc />
    /// <remarks>
    /// By default (#624, #683; <c>SHARPLIGHT_MTL_ASYNC=0</c> turns it off), except when every execution is
    /// profiled (<see cref="Profile"/>), the segment computes data-dependent counts (read back at once) or streams its weights (the CPU
    /// copies them into memory the graph's streamed segments share).
    /// </remarks>
    public bool ExecutesAsynchronously => DiagnosticSwitches.Asynchronous && !Profile && _program.ProducedSymbols.Count == 0 && _streamedWeights.Count == 0;

    /// <summary>Called by <see cref="MetalPendingWork.Wait"/> when an execution of this segment completed.</summary>
    internal void Completed(double gpuMs, double waitMs)
    {
        _lastGpuMs = gpuMs;
        _lastRunTimings = _lastRunTimings with { GpuMs = gpuMs, WaitMs = waitMs };
    }

    /// <summary>Per-launch GPU timing: every launch runs in its own command buffer. Defaults to on with <c>SHARPLIGHT_MTL_PROFILE=1</c>.</summary>
    public bool Profile { get; set; } = DiagnosticSwitches.Profile;

    /// <summary>Accumulated GPU time per launch name (key: "&lt;launch&gt; T=&lt;tokens&gt;").</summary>
    public Dictionary<string, (double Ms, int Count, double MinMs)> ProfileData { get; } = [];

    /// <inheritdoc />
    IReadOnlyDictionary<string, (double Ms, int Count, double MinMs)> IProfiledSegment.ProfileData => ProfileData;

    /// <summary>Clears <see cref="ProfileData"/>.</summary>
    public void ResetProfile() => ProfileData.Clear();

    /// <summary>Formats <see cref="ProfileData"/> as a table, heaviest first.</summary>
    /// <param name="top">Rows to list.</param>
    public string ProfileReport(int top = 30)
    {
        double total = ProfileData.Values.Sum(v => v.Ms);
        var sb = new System.Text.StringBuilder($"GPU time {total:F2} ms\n");
        foreach (var (k, v) in ProfileData.OrderByDescending(kv => kv.Value.Ms).Take(top))
        {
            sb.AppendLine($"{v.Ms,10:F3} ms {100 * v.Ms / total,5:F1}% {v.Count,6}x  min {v.MinMs * 1000,8:F1} us  {k}");
        }

        return sb.ToString();
    }

    /// <summary>Allocates (or borrows) the buffer of <paramref name="b"/>; returns the bytes this segment newly holds.</summary>
    private long AllocateBuffer(BufferDecl b)
    {
        if (b.Kind == BufferKind.Weight && b.Weight is { } w && _options.SharedWeights is { } shared)
        {
            // Weights shared with the other compiled models of this source on the device (e.g. a draft head's LM head).
            var lease = shared.Acquire(_dev, WeightBufferKey.For(w, LayoutName(b)), b.Bytes, () => AllocateWeight(b), _dev.Free);
            _leases[b] = lease;
            _alloc[b] = lease.Buffer;
            return lease.MustFill ? b.Bytes : 0;
        }

        // The values that cross the graph's segments on this device share memory by their live ranges (a value one segment leaves to a later
        // one has one place for both): a view at the value's offset.
        if (_segmentIo.TryGetValue(b, out var io))
        {
            var plan = _options.SegmentIo!;
            long added = ShareArena(_options.StateScope!, $"segment-io{plan.DeviceSlot}", b, plan.Bytes, "segment inputs and outputs");
            _alloc[b] = new MetalBuffer(_alloc[b].Handle, Math.Max(16, b.Bytes), io.Offset);
            return added;
        }

        // The segments of one graph on this device share each state (its nodes may be split by other devices' nodes).
        var sharedStates = b.Kind == BufferKind.State && b.State is not null && _options.StateScope is { } scope
            ? _dev.SharedStates.GetOrCreateValue(scope) : null;
        if (sharedStates is not null && sharedStates.TryGetValue(b.State!, out var existing))
        {
            _alloc[b] = existing;
            _borrowedStates.Add(b);
            return 0;
        }

        _alloc[b] = b.Kind == BufferKind.Weight ? AllocateWeight(b) : _dev.Allocate(b.Bytes, $"{b.Kind.ToString().ToLowerInvariant()} buffer {b.Name}");
        sharedStates?.Add(b.State!, _alloc[b]);
        return _alloc[b].WrapsHostMemory ? 0 : b.Bytes;
    }

    /// <summary>Takes the buffer of <paramref name="b"/> from the arena <paramref name="key"/> of <paramref name="scope"/> on the device; returns the bytes newly allocated.</summary>
    private long ShareArena(object scope, string key, BufferDecl b, long bytes, string purpose)
    {
        var arenas = _dev.SharedArenas.GetOrCreateValue(scope);
        SharedArena<MetalBuffer>? arena;
        lock (arenas)
        {
            if (!arenas.TryGetValue(key, out arena))
            {
                arenas[key] = arena = new SharedArena<MetalBuffer>();
            }
        }

        var shared = arena.Acquire(bytes, n => _dev.Allocate(n, purpose), _dev.Free, out bool allocated);
        _sharedArenas[b] = shared;
        _alloc[b] = shared.Buffer;
        return allocated ? shared.Bytes : 0;
    }

    /// <inheritdoc />
    /// <remarks>The copy (a CPU copy into shared storage) runs on a worker thread, while the caller runs the segment before this one.</remarks>
    public void BeginStreaming()
    {
        if (_streamedWeights.Count > 0 && _streaming is null && !WeightsResident)
        {
            _streaming = Task.Run(() => CopyStreamedWeights(null));
        }
    }

    /// <inheritdoc />
    /// <remarks>True when an expert bank of the streamed weights is stored as is in mapped memory (its experts are copied apart).</remarks>
    public bool StreamsSelectedExperts => _streamedBanks.Count > 0;

    /// <inheritdoc />
    /// <remarks>The selection is taken on the calling thread; the copy runs on a worker thread, as <see cref="BeginStreaming()"/>'s.</remarks>
    public void BeginStreaming(ReadOnlySpan<int> expertIds)
    {
        if (!StreamsSelectedExperts || _streaming is not null || WeightsResident)
        {
            BeginStreaming();
            return;
        }

        var used = new bool[_streamedBanks.Values.Max()];
        foreach (int id in expertIds)
        {
            if ((uint)id < (uint)used.Length)
            {
                used[id] = true;
            }
        }

        _streaming = Task.Run(() => CopyStreamedWeights(used));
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
                stale.GetAwaiter().GetResult();
                _streaming = null;
            }
        }
    }

    /// <summary>
    /// Waits for the copy <see cref="BeginStreaming()"/> started, or copies the streamed weights now unless they are <see cref="WeightsResident"/>.
    /// </summary>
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
            CopyStreamedWeights(null);
        }
        else
        {
            streaming.GetAwaiter().GetResult();
        }
    }

    /// <summary>
    /// Copies the streamed weights into their shared buffers: with <paramref name="usedExperts"/>, of the expert banks
    /// (<see cref="_streamedBanks"/>) only the experts it marks, in runs of consecutive experts at their places in the bank. Every execution
    /// with streamed weights waits for its command buffers (<see cref="ExecutesAsynchronously"/> is false) and the graph's streamed segments alternate between memories, so no kernel reads the memory meanwhile.
    /// </summary>
    private void CopyStreamedWeights(bool[]? usedExperts)
    {
        long total = 0;
        var timer = Stopwatch.StartNew();
        foreach (var buffer in _streamedWeights)
        {
            if (usedExperts is null || !_streamedBanks.TryGetValue(buffer, out int experts))
            {
                CopyWeight(buffer, _alloc[buffer]);
                total += buffer.Bytes;
                continue;
            }

            long expertBytes = buffer.Bytes / experts;
            for (int e = 0; e < experts; e++)
            {
                int run = 0;
                while (e + run < experts && usedExperts[e + run])
                {
                    run++;
                }

                if (run > 0)
                {
                    CopyExperts(buffer, experts, e, run);
                    total += run * expertBytes;
                    e += run;
                }
            }
        }

        if (DiagnosticSwitches.TimingLog(_options) is { } timingLog)
        {
            string selected = usedExperts is null ? "" : $", {usedExperts.Count(u => u)} experts of {usedExperts.Length} selected";
            timingLog($"[stream] segment {Segment.Index}: {total / 1e9:F2} GB in {timer.Elapsed.TotalMilliseconds:F1} ms{selected}");
        }
    }

    /// <summary>
    /// Copies experts [<paramref name="first"/>, + <paramref name="count"/>) of a streamed expert bank of <paramref name="experts"/> experts
    /// to their places in its buffer: one range of a mapped bank, or each expert's rows of a piece of rows of every expert of a split bank
    /// (#768, #1009: <see cref="Models.WeightSourceMemory.PartPointer"/>) from where they lie in the mapped bank.
    /// </summary>
    private void CopyExperts(BufferDecl buffer, int experts, int first, int count)
    {
        long expertBytes = buffer.Bytes / experts;
        var source = buffer.Weight!.Source;
        if (source.TryGetPointer() != 0)
        {
            CopyWeightRange(buffer, _alloc[buffer], first * expertBytes, count * expertBytes);
            return;
        }

        for (int e = first; e < first + count; e++)
        {
            WeightCopier.CopyParallel((byte*)Models.WeightSourceMemory.PartPointer(source, e, experts), _alloc[buffer].Contents + e * expertBytes, expertBytes);
        }
    }

    /// <summary>
    /// The buffer of a weight: a view of its memory-mapped file (a wrapped range of it, see <see cref="MetalDevice.TryWrapMapping"/>) when
    /// the weight is stored as the kernels read it and belongs to a run of such weights (<see cref="_wrapRuns"/>), otherwise a new buffer
    /// the upload fills.
    /// </summary>
    private MetalBuffer AllocateWeight(BufferDecl b)
    {
        if (_wrapRuns.TryGetValue(b, out var run) && MappedWeightRuns.InPlace(b) is { } place)
        {
            // The mapped file, so that the first wrap of the mapping can read it with large file reads (#932).
            var w = b.Weight!;
            string? path = null;
            long mappingFileOffset = 0;
            if (w.Source.TryGetFileRange(out string filePath, out long fileOffset) && fileOffset - (place.Pointer - place.MappingBase) >= 0)
            {
                path = filePath;
                mappingFileOffset = fileOffset - (place.Pointer - place.MappingBase);
            }

            _wrapRunsByMapping ??= WrapRunsByMapping();
            if (_dev.TryWrapMapping(place.Pointer, b.Bytes, place.MappingBase, place.MappingLength, run.Start, run.Bytes, path, mappingFileOffset,
                _wrapRunsByMapping.GetValueOrDefault(place.MappingBase), _prefaultLocks) is { } wrapped)
            {
                return wrapped;
            }
        }

        return _dev.Allocate(b.Bytes, $"weight buffer {b.Name}");
    }

    /// <summary>
    /// Unlocks the mapped sources of the weights this segment copies (repacked, uploaded or streamed: every weight not wrapped in place)
    /// before the residency set that holds their copies is committed (#1307): the early prefault (#936) locks every weight of the mapping,
    /// and the locks the wrap took over hold them too, so a Q8_0 model (repacked) was wired twice — 8.2 GB locked plus 8.7 GB resident hung
    /// the 16 GB Mac mini (kernel watchdog). Only the wrapped runs stay locked until the commit (#1052).
    /// </summary>
    private void ReleaseCopiedSourceLocks(int segmentIndex)
    {
        var copied = new Dictionary<nint, List<(nint Start, long Bytes)>>();
        foreach (var b in _program.Buffers)
        {
            if (b.Kind != BufferKind.Weight || b.Weight is not { } w || w.Source?.TryGetPointer() is not { } pointer || pointer == 0
                || !w.Source.TryGetMapping(out nint mappingBase, out _)
                || (_alloc.TryGetValue(b, out var buffer) && buffer.WrapsHostMemory))
            {
                continue;
            }

            if (!copied.TryGetValue(mappingBase, out var ranges))
            {
                copied[mappingBase] = ranges = [];
            }

            ranges.Add((pointer, w.ByteSize));
        }

        if (copied.Count == 0)
        {
            return;
        }

        long unlocked = _dev.UnlockEarlyPrefaults(copied);
        if (_prefaultLocks.Count > 0)
        {
            unlocked += MappedFilePrefault.UnlockInside(_prefaultLocks, copied.Values.SelectMany(r => r), Environment.SystemPageSize);
        }

        if (unlocked > 0 && DiagnosticSwitches.TimingLog(_options) is { } timingLog)
        {
            timingLog($"[load] segment {segmentIndex}: unlocked {unlocked / 1e6:F1} MB of copied weights' sources before the residency commit");
        }
    }

    /// <summary>The distinct runs of <see cref="_wrapRuns"/> grouped by the mapping they are in, each list sorted by start.</summary>
    private Dictionary<nint, List<(nint Start, long Bytes)>> WrapRunsByMapping()
    {
        var byMapping = new Dictionary<nint, List<(nint Start, long Bytes)>>();
        foreach (var (buffer, run) in _wrapRuns)
        {
            if (MappedWeightRuns.InPlace(buffer) is { } place)
            {
                if (!byMapping.TryGetValue(place.MappingBase, out var runs))
                {
                    byMapping[place.MappingBase] = runs = [];
                }

                runs.Add(run);
            }
        }

        foreach (var runs in byMapping.Values)
        {
            var distinct = runs.Distinct().OrderBy(r => r.Start).ToList();
            runs.Clear();
            runs.AddRange(distinct);
        }

        return byMapping;
    }

    /// <summary>Device layout of a weight buffer in <see cref="WeightBufferKey"/>: empty for the bytes as stored, else the repack.</summary>
    private static string LayoutName(BufferDecl b) => b.Repack == WeightRepack.None ? "" : $"metal:{b.Repack}:{b.RepackRowElements}";

    /// <summary>Copies the weights and constants into their buffers (unified memory: no staging, no GPU copy).</summary>
    private void UploadWeights()
    {
        var weights = _program.Buffers.Where(b => b.Kind == BufferKind.Weight && !_alloc[b].WrapsHostMemory
            && (!_leases.TryGetValue(b, out var l) || l.MustFill)).ToList();
        var ct = _options.CancellationToken;
        if (weights.Count > 0)
        {
            var materialized = WeightCopier.MaterializeInBackground(weights, ct);
            var progress = new LoadProgressCounter(_options.Progress, LoadStage.Uploading, weights.Sum(b => b.Bytes), _dev.Info.Name);
            try
            {
                foreach (var buffer in weights)
                {
                    ct.ThrowIfCancellationRequested();
                    CopyWeight(buffer, _alloc[buffer]);
                    progress.Add(buffer.Bytes);
                }
            }
            finally
            {
                try
                {
                    materialized.Wait(CancellationToken.None);
                }
                catch (AggregateException) when (ct.IsCancellationRequested)
                {
                    // The background reads stopped because of the cancellation.
                }
            }
        }

        foreach (var lease in _leases.Values)
        {
            if (lease.MustFill)
            {
                lease.Filled();
            }
        }

        foreach (var lease in _leases.Values)
        {
            lease.WaitFilled(ct);
        }
    }

    private static void CopyWeight(BufferDecl buffer, MetalBuffer destination) =>
        CopyWeightRange(buffer, destination, 0, buffer.Weight?.ByteSize ?? buffer.InitialData!.Length);

    /// <summary>
    /// Copies bytes [<paramref name="start"/>, + <paramref name="length"/>) of a weight to the same place in its buffer (for a repacked
    /// weight, the place of those units in the device layout, <see cref="WeightCopier.DeviceBytes"/>).
    /// </summary>
    private static void CopyWeightRange(BufferDecl buffer, MetalBuffer destination, long start, long length)
    {
        var source = buffer.Weight?.Source;
        nint pointer = source?.TryGetPointer() ?? 0;
        long rowBytes = buffer.Repack != WeightRepack.None ? WeightRepacker.RowBytes(buffer.Repack, buffer.RepackRowElements) : 1;
        long chunkBytes = Math.Max(rowBytes, WeightChunkBytes - WeightChunkBytes % rowBytes);
        long end = start + length;
        for (long done = start; done < end; done += chunkBytes)
        {
            long chunk = Math.Min(chunkBytes, end - done);
            WeightCopier.CopyChunk(buffer, source, pointer, done, chunk, destination.Contents + WeightCopier.DeviceBytes(buffer, done), rowBytes);
        }
    }

    // ---- I/O ---------------------------------------------------------------------------------
    /// <inheritdoc />
    /// <exception cref="ArgumentException">The data exceeds the size compiled for (see <see cref="CompileOptions.MaxTokens"/>).</exception>
    public void SetInput(Value value, ReadOnlySpan<byte> data)
    {
        if (!_program.InputRefs.TryGetValue(value, out var r))
        {
            return;
        }

        var a = _alloc[r.Buffer];
        // The pending execution may still read the input buffer.
        _pending.Wait();
        if (data.Length > a.Bytes - r.ByteOffset)
        {
            throw new ArgumentException($"Input {value.Name}: {data.Length} bytes exceeds the compiled maximum ({r.Buffer.Bytes}). Increase CompileOptions.MaxTokens.");
        }

        data.CopyTo(new Span<byte>(a.Contents + r.ByteOffset, data.Length));
    }

    /// <inheritdoc />
    /// <remarks>
    /// The producer's output buffer is copied into the input buffer by the CPU at the start of each execution (unified memory), unless both
    /// are the same memory (<see cref="CompileOptions.SegmentIo"/>).
    /// </remarks>
    public bool TryForwardFrom(Value input, ICompiledSegment producer)
    {
        if (producer is not MetalSegment source || source._dev != _dev
            || !_program.InputRefs.TryGetValue(input, out var r) || !source._program.OutputRefs.TryGetValue(input, out var o))
        {
            return false;
        }

        _forwarded[r.Buffer] = (source._alloc[o.Buffer], o.ByteOffset - r.ByteOffset, source);
        return true;
    }

    /// <inheritdoc />
    /// <remarks>
    /// Every buffer is in shared storage (unified memory): after both segments' pending work the CPU copies the bytes from the producer's
    /// output buffer into the input buffer, where <see cref="SetInput"/> would have written them (#1425).
    /// </remarks>
    public bool TryCopyInputFrom(Value input, long inputByteOffset, ICompiledSegment producer, Value output, long outputByteOffset, long bytes)
    {
        if (producer is not MetalSegment source || source._dev != _dev
            || !_program.InputRefs.TryGetValue(input, out var r) || !source._program.OutputRefs.TryGetValue(output, out var o)
            || _forwarded.ContainsKey(r.Buffer) || !source._alloc.TryGetValue(o.Buffer, out var from)
            || inputByteOffset < 0 || outputByteOffset < 0 || bytes < 0
            || r.ByteOffset + inputByteOffset + bytes > _alloc[r.Buffer].Bytes
            || o.ByteOffset + outputByteOffset + bytes > from.Bytes)
        {
            return false;
        }

        if (bytes == 0)
        {
            return true;
        }

        // The producer's last execution writes the bytes; this segment's pending execution may still read the input buffer.
        source._pending.Wait();
        _pending.Wait();
        byte* at = from.Contents + o.ByteOffset + outputByteOffset;
        byte* to = _alloc[r.Buffer].Contents + r.ByteOffset + inputByteOffset;
        if (at != to)
        {
            Buffer.MemoryCopy(at, to, bytes, bytes);
        }

        return true;
    }

    /// <inheritdoc />
    public void GetOutput(Value value, Span<byte> destination) => GetOutput(value, 0, destination);

    /// <inheritdoc />
    public void GetOutput(Value value, long byteOffset, Span<byte> destination)
    {
        var r = _program.OutputRefs[value];
        _pending.Wait();
        new ReadOnlySpan<byte>(_alloc[r.Buffer].Contents + r.ByteOffset + byteOffset, destination.Length).CopyTo(destination);
    }

    // ---- execution ---------------------------------------------------------------------------
    /// <inheritdoc />
    public void Execute(RunParameters parameters)
    {
        // The runtime scalars, inputs and states are in shared storage: the previous execution of the graph must be done with them.
        _pending.Wait();
        if (_streamedWeights.Count > 0)
        {
            StreamWeights();
        }

        var slots = new Span<uint>(_alloc[_program.RuntimeBuffer].Contents, 64);
        foreach (var (name, slot) in _program.ScalarSlots)
        {
            slots[slot] = parameters.Scalars.TryGetValue(name, out var v) ? (uint)v
                : throw new ArgumentException($"Runtime scalar '{name}' not provided.");
        }

        var bindings = new Bindings(RecordingSymbols(parameters));
        CopyForwardedInputs(bindings);
        var key = RecordingKey(bindings);
        long recordStart = Stopwatch.GetTimestamp();
        bool recorded = false;
        if (!_recorded.TryGetValue(key, out var recording))
        {
            recorded = true;
            CheckWithinCompiledBounds(bindings);
            EvictOldestRecording();
            recording = Record(_program.Launches, bindings);
            _recorded[key] = recording;
            _recordOrder.Enqueue(key);
            if (DiagnosticSwitches.Trace)
            {
                Console.Error.WriteLine($"[mtl] recorded {key}: {recording.Length} launches, {recording.Count(l => l.BarrierBefore)} barriers");
            }
        }

        double recordMs = recorded ? Stopwatch.GetElapsedTime(recordStart).TotalMilliseconds : 0;
        if (Profile)
        {
            RunProfiled(recording, key);
        }
        else
        {
            long submitStart = Stopwatch.GetTimestamp();
            Submit(recording);
            _lastRunTimings = new SegmentRunTimings(0, recordMs, Stopwatch.GetElapsedTime(submitStart).TotalMilliseconds, 0, recorded, false);
            if (!ExecutesAsynchronously)
            {
                _pending.Wait();
            }
        }

        PublishProducedSymbols(parameters);
    }

    /// <summary>The key of the recording for these bindings ("T=1" for a single symbol; allocation-free for up to two symbols).</summary>
    private string RecordingKey(Bindings bindings)
    {
        var symbols = _program.Symbols;
        return symbols.Count switch
        {
            0 => "",
            1 => $"{symbols[0]}={bindings[symbols[0]]}",
            _ => string.Join(",", symbols.Select(s => $"{s}={bindings[s]}")),
        };
    }

    /// <summary>
    /// The caller's symbol bindings, plus the data-dependent symbols this segment computes at their compile-time bounds: only the
    /// producing launch's own output depends on them, so recording them at the bound keeps one recording for every count.
    /// </summary>
    private IReadOnlyDictionary<string, long> RecordingSymbols(RunParameters parameters)
    {
        if (_program.ProducedSymbols.Count == 0)
        {
            return parameters.Symbols;
        }

        var symbols = new Dictionary<string, long>(parameters.Symbols);
        foreach (var symbol in _program.ProducedSymbols.Keys)
        {
            symbols[symbol] = _options.Bound(symbol);
        }

        return symbols;
    }

    /// <summary>Reads the data-dependent counts computed by the execution and binds them for the later segments and the caller.</summary>
    private void PublishProducedSymbols(RunParameters parameters)
    {
        foreach (var (symbol, slot) in _program.ProducedSymbols)
        {
            int count = *(int*)(_alloc[slot.Buffer].Contents + slot.ByteOffset);
            parameters.Symbols[symbol] = Math.Clamp(count, 0, _options.Bound(symbol));
        }
    }

    private void CopyForwardedInputs(Bindings bindings)
    {
        foreach (var r in _program.InputRefs.Values)
        {
            if (!_forwarded.TryGetValue(r.Buffer, out var f))
            {
                continue;
            }

            // The producer runs before this segment; when it belongs to another graph its work is not in this graph's pending work.
            f.Owner._pending.Wait();
            long size = UsedBytes(r, bindings);
            var destination = _alloc[r.Buffer];
            if (f.Source.Contents + r.ByteOffset + f.SourceOffset == destination.Contents + r.ByteOffset)
            {
                // Both are the same bytes of the memory of CompileOptions.SegmentIo: the producer wrote the value where this segment reads it.
                continue;
            }

            Buffer.MemoryCopy(f.Source.Contents + r.ByteOffset + f.SourceOffset, destination.Contents + r.ByteOffset, destination.Bytes - r.ByteOffset, size);
        }
    }

    /// <summary>Bytes of a tensor actually used under the given symbol bindings.</summary>
    private static long UsedBytes(TensorRef r, Bindings b)
    {
        long elems = r.MaxElements;
        if (r.Symbol is not null && r.Shape.Length > 0 && r.Shape[0] > 0)
        {
            elems = elems / r.Shape[0] * Math.Min(r.Shape[0], b[r.Symbol]);
        }

        return r.Type.ByteSize(elems);
    }

    private void CheckWithinCompiledBounds(Bindings bindings)
    {
        foreach (var symbol in _program.Symbols)
        {
            if (bindings[symbol] > _options.Bound(symbol))
            {
                throw new ArgumentException($"Symbol {symbol}={bindings[symbol]} exceeds the compiled bound.");
            }
        }
    }

    /// <summary>Keeps the recording cache bounded (data-dependent symbols can take a new value on every run).</summary>
    private void EvictOldestRecording()
    {
        if (_recorded.Count < MaxRecordings)
        {
            return;
        }

        _recorded.Remove(_recordOrder.Dequeue());
    }

    /// <inheritdoc />
    public void ResetState() => RunLaunches(_program.ResetLaunches);

    /// <inheritdoc/>
    public bool CanCopyStateRows => true;

    /// <inheritdoc/>
    /// <remarks>
    /// The buffers are in shared storage, so the rows are copied on the CPU once the graph's pending execution is done, after the
    /// work already submitted and before later work.
    /// </remarks>
    public void CopyStateRows(IReadOnlyCollection<string> states, int from, int to, int count)
    {
        _pending.Wait();
        foreach (var (b, source, destination, bytes) in StateRowCopies.Regions(_program, _borrowedStates, states, from, to, count, b => _alloc[b].Bytes))
        {
            byte* contents = _alloc[b].Contents;
            Buffer.MemoryCopy(contents + source, contents + destination, bytes, bytes);
        }
    }

    private void RunLaunches(IReadOnlyList<KernelLaunch> launches)
    {
        if (launches.Count == 0)
        {
            return;
        }

        Submit(Record(launches, new Bindings(new Dictionary<string, long>())));
        _pending.Wait();
    }

    /// <summary>Resolves the launches for <paramref name="bindings"/>: variant, pipeline, packed arguments, grid and barriers.</summary>
    private MetalRecordedLaunch[] Record(IReadOnlyList<KernelLaunch> launches, Bindings bindings)
    {
        var recorded = new List<MetalRecordedLaunch>(launches.Count);
        foreach (var (launch, _, variant, barrierBefore) in HazardTracker.Order(launches, bindings, reorder: !DiagnosticSwitches.Serial))
        {
            var grid = variant.Grid(bindings);
            if (grid.X == 0 || grid.Y == 0 || grid.Z == 0)
            {
                continue;
            }

            var pipeline = _dev.Pipeline(variant.Kernel);
            recorded.Add(new MetalRecordedLaunch(launch.Name, pipeline.Handle, new MTLSize(grid.X, grid.Y, grid.Z), pipeline.Threads,
                PackArguments(launch, bindings), barrierBefore));
        }

        return [.. recorded];
    }

    /// <summary>The kernel's parameter struct: every pointer (8 bytes) first, then the 32-bit scalars, as the kernels declare them.</summary>
    private byte[] PackArguments(KernelLaunch launch, Bindings bindings)
    {
        int pointers = launch.Args.Count(a => a is PointerArg);
        int bytes = pointers * 8 + (launch.Args.Count - pointers) * 4;
        var packed = new byte[Math.Max(16, (bytes + 15) & ~15)];
        fixed (byte* p = packed)
        {
            int offset = 0;
            foreach (var arg in launch.Args)
            {
                if (arg is PointerArg pointer)
                {
                    *(ulong*)(p + offset) = _alloc[pointer.Buffer].GpuAddress + (ulong)pointer.ByteOffset;
                    offset += 8;
                }
            }

            foreach (var arg in launch.Args)
            {
                switch (arg)
                {
                    case UIntArg u:
                        *(uint*)(p + offset) = u.Value;
                        offset += 4;
                        break;
                    case FloatArg f:
                        *(float*)(p + offset) = f.Value;
                        offset += 4;
                        break;
                    case SymbolArg s:
                        *(uint*)(p + offset) = (uint)(bindings[s.Symbol] * s.Multiplier);
                        offset += 4;
                        break;
                }
            }
        }

        return packed;
    }

    /// <summary>
    /// Waits for the graph's pending work, encodes <paramref name="launches"/> and commits them without waiting (the graph's pending work
    /// afterwards). A step of more than <see cref="MaxLaunchesPerCommandBuffer"/> launches goes into several command buffers, ordered by
    /// the segment's fence; with asynchronous submission (the default) the first one holds only <see cref="FirstCommandBufferLaunches"/> launches
    /// and is committed before the others are encoded.
    /// </summary>
    private void Submit(ReadOnlySpan<MetalRecordedLaunch> launches)
    {
        _pending.Wait();
        using var pool = AutoreleasePool.Push();
        _dev.Residency?.CommitPending();
        int start = 0;
        do
        {
            int count = start == 0 && launches.Length > 2 * FirstCommandBufferLaunches && DiagnosticSwitches.Asynchronous && !DiagnosticSwitches.SingleCommandBuffer
                ? FirstCommandBufferLaunches
                : Math.Min(MaxLaunchesPerCommandBuffer, launches.Length - start);
            nint commandBuffer = Encode(launches.Slice(start, count), waitForPrevious: start > 0, signalNext: start + count < launches.Length);
            ObjCRuntime.SendVoid(commandBuffer, Selectors.Commit);
            _pending.Add(this, commandBuffer);   // retained before the pool releases it
            start += count;
        }
        while (start < launches.Length);
    }

    /// <summary>Runs each launch in its own command buffer and accumulates its GPU time in <see cref="ProfileData"/>.</summary>
    private void RunProfiled(MetalRecordedLaunch[] launches, string key)
    {
        double total = 0;
        foreach (var launch in launches)
        {
            Submit(new ReadOnlySpan<MetalRecordedLaunch>(in launch));
            _pending.Wait();
            double ms = _lastGpuMs;
            total += ms;
            string name = $"{launch.Name} {key}";
            ProfileData[name] = ProfileData.TryGetValue(name, out var entry)
                ? (entry.Ms + ms, entry.Count + 1, Math.Min(entry.MinMs, ms))
                : (ms, 1, ms);
        }

        _lastGpuMs = total;
        _lastRunTimings = new SegmentRunTimings(total, 0, 0, 0, false, false);
    }

    /// <summary>Encodes <paramref name="launches"/> into a new (autoreleased) command buffer, not yet committed.</summary>
    /// <param name="launches">The launches.</param>
    /// <param name="waitForPrevious">Wait for the segment's fence first (the previous command buffer of the same execution).</param>
    /// <param name="signalNext">Update the segment's fence at the end (a later command buffer of the execution waits for it).</param>
    private nint Encode(ReadOnlySpan<MetalRecordedLaunch> launches, bool waitForPrevious, bool signalNext)
    {
        nint commandBuffer = ObjCRuntime.Send(_queue, Selectors.CommandBufferWithUnretainedReferences);
        nint encoder = ObjCRuntime.SendIndex(commandBuffer, Selectors.ComputeCommandEncoderWithDispatchType,
            DiagnosticSwitches.Serial ? MetalConstants.DispatchSerial : MetalConstants.DispatchConcurrent);
        if (commandBuffer == 0 || encoder == 0)
        {
            // Messages to nil do nothing: without this check the execution would "succeed" without running.
            throw new DeviceExecutionException(DeviceName, "Metal created no command buffer or encoder (out of memory or no GPU access).");
        }

        if (waitForPrevious)
        {
            ObjCRuntime.SendVoid(encoder, Selectors.WaitForFence, _fence);
        }

        // With the device's residency set attached to the queue every buffer is resident already.
        if (_dev.Residency is null)
        {
            fixed (nint* resources = _resources)
            {
                ObjCRuntime.SendVoid(encoder, Selectors.UseResources, resources, (nuint)_resources.Length, MetalConstants.UsageReadWrite);
            }
        }

        nint bound = 0;
        bool firstLaunch = true;
        foreach (var launch in launches)
        {
            if (launch.BarrierBefore && !firstLaunch && !DiagnosticSwitches.Serial)
            {
                ObjCRuntime.SendVoidIndex(encoder, Selectors.MemoryBarrierWithScope, MetalConstants.BarrierScopeBuffers);
            }

            firstLaunch = false;
            if (launch.Pipeline != bound)
            {
                ObjCRuntime.SendVoid(encoder, Selectors.SetComputePipelineState, launch.Pipeline);
                bound = launch.Pipeline;
            }

            fixed (byte* arguments = launch.Arguments)
            {
                ObjCRuntime.SendVoid(encoder, Selectors.SetBytes, arguments, (nuint)launch.Arguments.Length, 0);
            }

            ObjCRuntime.SendVoid(encoder, Selectors.DispatchThreadgroups, launch.Threadgroups, launch.Threads);
        }

        if (signalNext)
        {
            ObjCRuntime.SendVoid(encoder, Selectors.UpdateFence, _fence);
        }

        ObjCRuntime.SendVoid(encoder, Selectors.EndEncoding);
        return commandBuffer;
    }

    /// <summary>Number of dispatches and barriers of a step with the given token count.</summary>
    /// <param name="tokens">Value of every symbol.</param>
    public (int Dispatches, int Barriers) Stats(long tokens)
    {
        var bindings = new Bindings(_program.Symbols.ToDictionary(s => s, _ => tokens));
        var order = HazardTracker.Order(_program.Launches, bindings, reorder: !DiagnosticSwitches.Serial);
        return (order.Count, order.Count(o => o.BarrierBefore));
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        try
        {
            // No work of the segment may be in flight when its buffers are freed.
            _pending.Wait();
        }
        catch (Exception e) when (e is DeviceExecutionException or DeviceLostException)
        {
            // A failed command buffer of the last execution: its error belongs to a read that never came.
            Console.Error.WriteLine($"[mtl] segment {Segment.Index} disposed after a failed execution: {e.Message}");
        }

        try
        {
            // A copy BeginStreaming started without an execution may still write the shared weight buffers.
            _streaming?.Wait();
        }
        catch (AggregateException)
        {
            // Its failure belongs to the execution that never came.
        }

        _streaming = null;
        if (_inputStatistics is not null)
        {
            FlushInputStatisticsNow();
            _inputStatistics.Dispose();
            _inputStatistics = null;
        }

        _recorded.Clear();
        foreach (var (b, a) in _alloc)
        {
            if (_sharedArenas.TryGetValue(b, out var arena))
            {
                arena.Release();
            }
            else if (!_leases.ContainsKey(b) && !_borrowedStates.Contains(b))
            {
                _dev.Free(a);
            }
        }

        foreach (var lease in _leases.Values)
        {
            lease.Dispose();
        }

        _leases.Clear();
        _sharedArenas.Clear();
        _alloc.Clear();
        _resources = [];
        Foundation.Release(_fence);
        _fence = 0;
        if (_queue != 0)
        {
            _dev.ReleaseQueue(_options.SharedWeights, _queue);
            _queue = 0;
        }
    }
}
