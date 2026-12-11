using System.Diagnostics;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Runtime.Experts;
using Sharplight.Shaders.Lowering;
using Vortice.Vulkan;

namespace Sharplight.Vulkan;

/// <summary>
/// A compiled segment on a Vulkan device: owns the buffers of its <see cref="KernelProgram"/> and
/// replays pre-recorded command buffers (one per distinct binding of symbolic dims, e.g. T=1 for
/// decode). Per-step values (n_past) live in a small host-visible runtime buffer, so the decode
/// command buffer is recorded once and re-submitted for every token.
/// </summary>
internal sealed unsafe class VulkanSegment : IStreamedSegment, IDiskExpertBankSegment, IPartialOutputSegment, IDeviceForwardingSegment, IDeviceInputCopySegment, IProfiledSegment
{
    private readonly VulkanDevice _dev;
    private readonly KernelProgram _program;
    private readonly Dictionary<BufferDecl, Allocation> _alloc = [];
    /// <summary>Weight buffers held through <see cref="CompileOptions.SharedWeights"/> (their allocations are freed by the lease).</summary>
    private readonly Dictionary<BufferDecl, SharedWeightLease<Allocation>> _leases = [];
    private readonly HashSet<BufferDecl> _borrowedStates = [];   // state buffers another segment of the same graph allocated (and frees)
    /// <summary>Activation buffers shared with the model's other segments on this device (see <see cref="SharedArena{T}"/>).</summary>
    private readonly Dictionary<BufferDecl, SharedArenaBuffer<Allocation>> _sharedArenas = [];
    /// <summary>With <see cref="CompileOptions.StreamWeights"/>: the weight buffers, copied in at every execution (see <see cref="StreamWeights"/>).</summary>
    private readonly List<BufferDecl> _streamedWeights = [];
    /// <summary>The copy of the streamed weights that <see cref="BeginStreaming()"/> started on a worker thread, until an execution waits for it.</summary>
    private Task? _streaming;
    /// <summary>
    /// The expert banks of the streamed weights stored as is in mapped memory and their experts: <see cref="BeginStreaming(ReadOnlySpan{int})"/>
    /// copies only the experts a pass selects of them.
    /// </summary>
    private readonly Dictionary<BufferDecl, int> _streamedBanks = [];
    /// <summary>
    /// The whole expert banks of a streamed compilation whose experts are on disk (<see cref="IComputeDevice.StreamsFromExpertCache"/>):
    /// <see cref="BeginStreaming()"/> fills them from the expert cache's slots.
    /// </summary>
    private readonly List<StreamedDiskBank<BufferDecl>> _streamedDisk = [];
    /// <summary>With <see cref="CompileOptions.SparseExpertSlots"/>: the expert ids input, the experts of the banks and the gathered tables.</summary>
    private readonly SparseExpertLayout? _sparse;
    /// <summary>The experts the last <see cref="SetInput"/> of the ids selected, in slot order (copied in at the next execution).</summary>
    private readonly SparseExpertSelection? _sparseSelection;
    /// <summary>With <see cref="CompileOptions.SparseExpertSlots"/>: the expert banks and tables, with the bytes of one expert.</summary>
    private readonly List<(BufferDecl Buffer, long ExpertBytes)> _sparseWeights = [];
    /// <summary>The mapped weight sources this segment imported (<see cref="VulkanDevice.HostImports"/>), released on dispose.</summary>
    private readonly List<nint> _imports = [];
    /// <summary>Host-visible mirrors of Input/Runtime (upload) and Output (readback) buffers. Kernels only
    /// touch device-local memory; the command buffer copies staging ↔ device at its start/end.</summary>
    private readonly Dictionary<BufferDecl, Allocation> _staging = [];
    private readonly Dictionary<string, VkCommandBuffer[]> _recorded = [];

    /// <summary>Barrier placement of each recorded launch set (see <see cref="HazardTracker.Order(IReadOnlyList{KernelLaunch}, Bindings, bool, Dictionary{string, ValueTuple{int, bool}[]}, int)"/>).</summary>
    private readonly Dictionary<string, (int Index, bool BarrierBefore)[]> _orders = [];
    /// <summary>Inputs copied from an earlier segment's device output instead of from staging (<see cref="TryForwardFrom"/>).</summary>
    private readonly Dictionary<BufferDecl, (Allocation Source, long SourceOffset)> _forwarded = [];
    /// <summary>The input and output buffers that live in the memory of <see cref="CompileOptions.SegmentIo"/>, with their offsets there.</summary>
    private readonly IReadOnlyDictionary<BufferDecl, (long Offset, bool HostInput)> _segmentIo;
    /// <summary>The holds on the staging memory of <see cref="_segmentIo"/>, whose ranges have the offsets of the device memory's.</summary>
    private readonly Dictionary<BufferDecl, SharedArenaBuffer<Allocation>> _sharedStaging = [];
    /// <summary>When each recording was last submitted (<see cref="_useClock"/>), for least-recently-used eviction.</summary>
    private readonly Dictionary<string, long> _lastUse = [];
    private long _useClock;
    /// <summary>
    /// Most steps kept recorded per segment (one per distinct symbol binding). A serving engine's batched steps take many shapes
    /// (decode rows plus prompt chunks of any length, and every row count while a round drains): gpt-oss-20b at 64 streams
    /// recorded ~75 shapes per loadgen round at 2-20 ms each with 64 recordings kept first-in first-out.
    /// </summary>
    private const int MaxRecordings = 256;
    /// <summary>
    /// Most launches recorded into one command buffer. NVIDIA (Blackwell, driver 610) loses the device (Xid 13,
    /// SKEDCHECK36_DEPENDENCE_COUNTER_UNDERFLOW) once a command buffer holds more than about 65.8k dispatches, with or without
    /// barriers between them; graphs with that many launches (swin2sr: ~150k tiny concats) are split into several command
    /// buffers that are still submitted together.
    /// </summary>
    private const int MaxLaunchesPerCommandBuffer = 32768;
    private readonly CompileOptions _options;
    private readonly VkFence _fence;

    /// <summary>
    /// The command buffer of the last <see cref="TryCopyInputFrom"/> copy, submitted without waiting (#1496), and the fence it signals; freed by
    /// <see cref="ReleaseInputCopy"/>. The fence is created by the first copy.
    /// </summary>
    private VkCommandBuffer _inputCopyCb;
    private VkFence _inputCopyFence;
    /// <summary>This segment's own command pool (pools are externally synchronized; segments of different models run on different threads).</summary>
    private readonly VkCommandPool _pool;
    /// <summary>Command pool on the device's transfer queue family (null handle without one), for the download command buffers.</summary>
    private readonly VkCommandPool _transferPool;
    /// <summary>Signalled by the compute submission, waited for by the download on the transfer queue.</summary>
    private readonly VkSemaphore _computeDone;
    /// <summary>Download command buffers on the transfer queue per recording key, for recordings that download on it (see <see cref="UsesTransferQueue"/>).</summary>
    private readonly Dictionary<string, VkCommandBuffer> _downloads = [];
    private readonly VkQueryPool _stepPool;
    private int _disposed;

    /// <summary>GPU time (first to last command) of the most recent non-profiled <see cref="Execute(RunParameters)"/>, in ms (waits for it).</summary>
    public double LastGpuMs
    {
        get
        {
            WaitForCompletion();
            return _lastGpuMs;
        }
        private set => _lastGpuMs = value;
    }

    private double _lastGpuMs;
    /// <summary>Whether a submitted execution has not been waited for yet (<see cref="WaitForCompletion"/>).</summary>
    private volatile bool _pending;
    private readonly object _completion = new();
    private SegmentRunTimings _lastRunTimings;
    private SegmentRunTimings _pendingTimings;

    /// <inheritdoc />
    public bool RecordsShapes => true;

    /// <inheritdoc />
    /// <remarks>
    /// True unless executions are profiled or split by a submission budget: an execution returns once its command buffers are submitted,
    /// and the segment waits for its fence before it reads an output, takes an input or runs again.
    /// </remarks>
    public bool ExecutesAsynchronously => !Profile && _dev.SubmissionBudgetMs <= 0 && _program.ProducedSymbols.Count == 0;

    /// <inheritdoc />
    /// <remarks>Waits for the execution.</remarks>
    public SegmentRunTimings LastRunTimings
    {
        get
        {
            WaitForCompletion();
            return _lastRunTimings;
        }
    }

    /// <summary>Waits for the submitted execution, if any, and reads its timestamps. Thread-safe.</summary>
    internal void WaitForCompletion()
    {
        if (!_pending)
        {
            return;
        }

        lock (_completion)
        {
            if (!_pending)
            {
                return;
            }

            long start = Stopwatch.GetTimestamp();
            var fence = _fence;
            _dev.CheckDevice(_dev.Api.vkWaitForFences(1, &fence, true, ulong.MaxValue));
            double waitMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            ulong* ts = stackalloc ulong[2];
            if (_dev.Timestamps && _dev.Api.vkGetQueryPoolResults(_stepPool, 0, 2, 16, ts, 8, VkQueryResultFlags.Bit64) == VkResult.Success)
            {
                _lastGpuMs = (ts[1] - ts[0]) * _dev.Phys.TimestampPeriod * 1e-6;
            }

            _lastRunTimings = _pendingTimings with { GpuMs = _lastGpuMs, WaitMs = waitMs };
            _pending = false;
        }
    }

    /// <inheritdoc />
    public GraphSegment Segment { get; }
    /// <inheritdoc />
    public long DeviceMemoryBytes { get; }

    /// <summary>
    /// Per-dispatch GPU timing. When on, every Execute records a fresh command buffer with
    /// timestamps and accumulates <see cref="ProfileData"/>. Defaults to on when <c>SHARPLIGHT_VK_PROFILE</c> is 1 or 2.
    /// </summary>
    public bool Profile { get; set; } = DiagnosticSwitches.Profile;

    /// <summary>Accumulated GPU time per launch kind (key: "&lt;op&gt; [shape] &lt;entry&gt; T=&lt;tokens&gt;").</summary>
    public Dictionary<string, (double Ms, int Count, double MinMs)> ProfileData { get; } = [];

    /// <inheritdoc />
    IReadOnlyDictionary<string, (double Ms, int Count, double MinMs)> IProfiledSegment.ProfileData => ProfileData;

    /// <summary>Formats <see cref="ProfileData"/> as a table, heaviest first.</summary>
    /// <param name="top">Rows to list.</param>
    public string ProfileReport(int top = 30) => ProfileTable.Format(ProfileData, top);

    /// <summary>Clears <see cref="ProfileData"/>.</summary>
    public void ResetProfile() => ProfileData.Clear();

    /// <summary>The full labels of the program's launches, in program order (tests count launches the profile keys merge).</summary>
    internal IEnumerable<string> LaunchLabels => _program.Launches.Select(l => l.Name);

    internal VulkanSegment(VulkanDevice dev, GraphSegment segment, KernelProgram program, CompileOptions options)
    {
        _dev = dev;
        _program = program;
        _options = options;
        _segmentIo = SegmentIoBuffers.Of(program, segment, options);
        Segment = segment;

        _pool = dev.CreateCommandPool();
        if (dev.TransferFamily >= 0)
        {
            var tpci = new VkCommandPoolCreateInfo { queueFamilyIndex = (uint)dev.TransferFamily, flags = VkCommandPoolCreateFlags.ResetCommandBuffer };
            VkCommandPool transferPool;
            dev.Api.vkCreateCommandPool(&tpci, null, &transferPool).CheckResult();
            _transferPool = transferPool;
            var sci = new VkSemaphoreCreateInfo();
            VkSemaphore semaphore;
            dev.Api.vkCreateSemaphore(&sci, null, &semaphore).CheckResult();
            _computeDone = semaphore;
        }

        var fci = new VkFenceCreateInfo();
        VkFence f;
        dev.Api.vkCreateFence(&fci, null, &f).CheckResult();
        _fence = f;
        var qci = new VkQueryPoolCreateInfo { queryType = VkQueryType.Timestamp, queryCount = 2 };
        VkQueryPool qp;
        _dev.CheckDevice(_dev.Api.vkCreateQueryPool(&qci, null, &qp));
        _stepPool = qp;

        long bytes = 0;
        int streamedInputs = 0;
        int streamedOutputs = 0;
        try
        {
            if (options.StreamWeights && options.SparseExpertSlots > 0)
            {
                if (dev.HostImports is null)
                {
                    throw new NotSupportedException("Sparse expert streaming needs imported host memory (VK_EXT_external_memory_host).");
                }

                _sparse = SparseExpertLayout.Of(segment);
                _sparseSelection = new SparseExpertSelection(_sparse.Experts, options.SparseExpertSlots);
                // Import the banks' sources before allocating anything: drivers may refuse some memory (file mappings), and a sparse
                // compilation that would copy through staging is not used.
                foreach (var b in program.Buffers.Where(b => b.Kind == BufferKind.Weight && b.Weight is not null && !_sparse.Tables.Contains(b.Weight)))
                {
                    if (!TryImportSource(b))
                    {
                        throw new NotSupportedException($"Sparse expert streaming: the device does not import the mapped source of {b.Name}.");
                    }
                }
            }

            IReadOnlyDictionary<BufferDecl, (int Rank, long Bytes)>? streamRanks = null;
            IReadOnlyDictionary<Models.WeightInfo, int>? banks = null;
            foreach (var b in program.Buffers)
            {
                ulong size = (ulong)Math.Max(16, b.Bytes);
                if (b.Kind == BufferKind.Weight && b.Weight is not null && _sparse is { } sparse && options.StateScope is { } sparseScope)
                {
                    bytes += AllocateSparseWeight(b, sparse, sparseScope);
                    continue;
                }

                // Streamed weights: the streamed segments of one graph on this device share the memory, by the weights' rank in size.
                if (b.Kind == BufferKind.Weight && options.StreamWeights && _sparse is null && options.StateScope is { } streamScope)
                {
                    streamRanks ??= StreamedWeightRanks.Of(program, options);
                    bytes += ShareArena(dev, streamScope, $"stream{options.StreamBuffer}:{streamRanks[b].Rank}", b, (ulong)Math.Max(16, streamRanks[b].Bytes));
                    _streamedWeights.Add(b);
                    if (b.Weight is { } onDisk && b.Repack == WeightRepack.None && b.InitialData is null && options.DiskExperts?.Find(onDisk) is { } disk
                        && b.Bytes == onDisk.ByteSize && b.Bytes % disk.Experts == 0)
                    {
                        // Filled from the expert cache's slots, never from the file's mapping.
                        ImportExpertCache();
                        _streamedDisk.Add(new StreamedDiskBank<BufferDecl>(b, disk));
                        continue;
                    }

                    TryImportSource(b);
                    banks ??= StreamedExpertBanks.Of(segment);
                    // Constants baked into the graph (InitialData, e.g. Engram's token map) have no WeightInfo.
                    if (b.Weight is { } streamed && banks.TryGetValue(streamed, out int experts) && b.Repack == WeightRepack.None && b.InitialData is null
                        && b.Bytes == streamed.ByteSize && b.Bytes % experts == 0 && WeightSourceMemory.HasPartPointers(streamed.Source, experts))
                    {
                        _streamedBanks[b] = experts;
                    }

                    continue;
                }

                if (b.Kind == BufferKind.Weight && b.Weight is { } w && options.SharedWeights is { } shared)
                {
                    // Weights shared with the other compiled models of this source on the device (e.g. a draft head's LM head).
                    var lease = shared.Acquire(dev, WeightBufferKey.For(w, LayoutName(b)), b.Bytes,
                        () => dev.Memory.Allocate(size, MemoryUsage.Device, Purpose(b)), dev.Memory.Free);
                    _leases[b] = lease;
                    _alloc[b] = lease.Buffer;
                    bytes += lease.MustFill ? b.Bytes : 0;
                    continue;
                }

                // The segments of one graph on this device run one after another and share their transient buffers.
                if (b.Kind == BufferKind.Activations && options.StateScope is { } arenaScope)
                {
                    bytes += ShareArena(dev, arenaScope, b.Name, b, size);
                    continue;
                }

                // The values that cross the graph's segments on this device share memory by their live ranges (a value one segment leaves to
                // a later one has one place for both); their staging memory is taken when a copy first needs it (Staging).
                if (_segmentIo.TryGetValue(b, out var io))
                {
                    bytes += ShareSegmentIo(b, io.Offset);
                    continue;
                }

                // The streamed compilations of a graph's CPU expert segments run one at a time, each from its inputs set by the host to its
                // outputs read back: their device-side input and output buffers are shared too (by ordinal: the layers' value names differ;
                // not inputs holding graph inputs, which the caller sets for every segment before a run); each keeps its own staging memory.
                if (b.Kind is BufferKind.Input or BufferKind.Output && options.StreamWeights && options.StateScope is { } ioScope
                    && (b.Kind == BufferKind.Output || program.InputRefs.All(kv => kv.Value.Buffer != b || kv.Key.Kind == ValueKind.Intermediate)))
                {
                    bytes += ShareArena(dev, ioScope, $"streamed-{b.Kind}:{(b.Kind == BufferKind.Input ? streamedInputs++ : streamedOutputs++)}", b, size);
                    _staging[b] = b.Kind == BufferKind.Input
                        ? dev.Memory.Allocate(size, MemoryUsage.Upload, "upload staging of " + Purpose(b))
                        : dev.Memory.Allocate(size, MemoryUsage.Readback, "readback staging of " + Purpose(b));
                    continue;
                }

                // The segments of one graph on this device share each state (its nodes may be split by other devices' nodes).
                var sharedStates = b.Kind == BufferKind.State && b.State is not null && options.StateScope is { } scope
                    ? dev.SharedStates.GetOrCreateValue(scope) : null;
                if (sharedStates is not null && sharedStates.TryGetValue(b.State!, out var existing))
                {
                    _alloc[b] = existing;
                    _borrowedStates.Add(b);
                    continue;
                }

                _alloc[b] = dev.Memory.Allocate(size, MemoryUsage.Device, Purpose(b));
                sharedStates?.Add(b.State!, _alloc[b]);
                bytes += b.Bytes;
                if (b.Kind is BufferKind.Input or BufferKind.Runtime)
                {
                    _staging[b] = dev.Memory.Allocate(size, MemoryUsage.Upload, "upload staging of " + Purpose(b));
                }
                else if (b.Kind == BufferKind.Output)
                {
                    _staging[b] = dev.Memory.Allocate(size, MemoryUsage.Readback, "readback staging of " + Purpose(b));
                }
            }
            DeviceMemoryBytes = bytes;
            var swUp = Stopwatch.StartNew();
            if (_streamedWeights.Count == 0)
            {
                UploadWeights();
            }
            if (DiagnosticSwitches.TimingLog(options) is { } timingLog)
            {
                timingLog($"[load] upload segment {segment.Index}: {swUp.ElapsedMilliseconds} ms, {program.Buffers.Where(b => b.Kind == BufferKind.Weight).Sum(b => b.Bytes) / 1e9:F2} GB");
            }

            KernelLaunch.WaitForKernels(program.ResetLaunches, options.CancellationToken);
            RunLaunches(program.ResetLaunches);
            if (program.InputStatistics.Count > 0)
            {
                ZeroInputStatistics([.. program.InputStatistics.Select(st => st.Buffer)]);
                _inputStatistics = InputStatisticsReadback.Register(program, () => Volatile.Read(ref _disposed) != 0, FlushInputStatisticsNow);
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>The registration of the segment's input statistics with their collector (<see cref="KernelProgram.InputStatistics"/>), or null.</summary>
    private IDisposable? _inputStatistics;

    private void FlushInputStatisticsNow()
    {
        _dev.ThrowIfDisposed();
        WaitForCompletion();
        InputStatisticsReadback.AddTo(_program, (b, bytes) =>
        {
            var source = _alloc[b];
            ulong length = (ulong)bytes.Length;
            var staging = _dev.Memory.Allocate(length, MemoryUsage.Readback, "readback of " + b.Name);
            try
            {
                _dev.Immediate(cb =>
                {
                    Barrier(cb, VkPipelineStageFlags.AllCommands, VkAccessFlags.MemoryWrite, VkPipelineStageFlags.Transfer, VkAccessFlags.TransferRead);
                    var region = new VkBufferCopy { srcOffset = source.Offset, dstOffset = staging.Offset, size = length };
                    _dev.Api.vkCmdCopyBuffer(cb, source.Buffer, staging.Buffer, 1, &region);
                    Barrier(cb, VkPipelineStageFlags.Transfer, VkAccessFlags.TransferWrite, VkPipelineStageFlags.Host, VkAccessFlags.HostRead);
                });
                new ReadOnlySpan<byte>(staging.Mapped, bytes.Length).CopyTo(bytes);
            }
            finally
            {
                _dev.Memory.Free(staging);
            }
        }, ZeroInputStatistics);
    }

    private void ZeroInputStatistics(IReadOnlyList<BufferDecl> buffers)
    {
        _dev.Immediate(cb =>
        {
            Barrier(cb, VkPipelineStageFlags.AllCommands, VkAccessFlags.MemoryRead | VkAccessFlags.MemoryWrite, VkPipelineStageFlags.Transfer, VkAccessFlags.TransferWrite);
            foreach (var b in buffers)
            {
                var a = _alloc[b];
                _dev.Api.vkCmdFillBuffer(cb, a.Buffer, a.Offset, (ulong)b.Bytes, 0);
            }

            Barrier(cb, VkPipelineStageFlags.Transfer, VkAccessFlags.TransferWrite, VkPipelineStageFlags.AllCommands, VkAccessFlags.MemoryRead | VkAccessFlags.MemoryWrite);
        });
    }

    /// <summary>
    /// Allocates a weight buffer of a sparse segment and imports its mapped source: an expert bank holds
    /// <see cref="CompileOptions.SparseExpertSlots"/> experts (shared with the model's other sparse segments on the device, by bank ordinal);
    /// a gathered per-expert table keeps all its rows, zeroed once: gathers clamp the ids to the table, so the ids of -1 (no expert) read
    /// the rows past the slots, which stay zero. Returns the bytes newly allocated (the banks' sources are imported
    /// before).
    /// </summary>
    /// <exception cref="NotSupportedException">The weight is repacked or its experts are not memory-mapped.</exception>
    private long AllocateSparseWeight(BufferDecl b, SparseExpertLayout sparse, object scope)
    {
        if (b.Repack != WeightRepack.None || b.InitialData is not null || b.Bytes % sparse.Experts != 0 || b.Bytes != b.Weight!.ByteSize
            || !WeightSourceMemory.HasPartPointers(b.Weight.Source, sparse.Experts))
        {
            throw new NotSupportedException($"Sparse expert streaming: {b.Name} is repacked or not memory-mapped.");
        }

        long expertBytes = b.Bytes / sparse.Experts;
        bool table = sparse.Tables.Contains(b.Weight);
        ulong size = (ulong)Math.Max(16, table ? b.Bytes : _options.SparseExpertSlots * expertBytes);
        bool allocated = ShareArena(_dev, scope, "sparse:" + _sparseWeights.Count, b, size) > 0;
        _sparseWeights.Add((b, expertBytes));
        if (table && allocated)
        {
            var target = _alloc[b];
            _dev.Immediate(cb => _dev.Api.vkCmdFillBuffer(cb, target.Buffer, target.Offset, size & ~3UL, 0));
        }

        if (table)
        {
            TryImportSource(b);
        }

        return allocated ? (long)size : 0;
    }

    /// <summary>
    /// Imports the mapped source of a weight stored as is (<see cref="VulkanDevice.HostImports"/>), for a piece of rows of every expert of a
    /// split bank the bank it was cut from (<see cref="WeightSourceMemory.TryGetHostRange"/>: one import shared by its pieces); false when
    /// it is not imported.
    /// </summary>
    private bool TryImportSource(BufferDecl b)
    {
        if (b.Repack != WeightRepack.None || b.InitialData is not null || b.Weight?.Source is not { } weightSource
            || !WeightSourceMemory.TryGetHostRange(weightSource, out nint source, out long bytes))
        {
            return false;
        }

        if (weightSource.TryGetPointer() != 0)
        {
            bytes = b.Bytes;
        }

        if (_dev.HostImports is not { } imports || !imports.TryImport((byte*)source, bytes))
        {
            return false;
        }

        _imports.Add(source);
        return true;
    }

    /// <summary>
    /// Queues the copy of experts [<paramref name="first"/>, + <paramref name="count"/>) of an expert bank of <paramref name="experts"/> experts
    /// to <paramref name="destinationOffset"/> of <paramref name="destination"/>: one range of a mapped bank, or each expert's rows of a piece of
    /// rows of every expert (#768, <see cref="WeightSourceMemory.PartPointer"/>) from where they lie in the bank.
    /// </summary>
    private static void UploadExperts(WeightUploader uploader, BufferDecl b, int experts, int first, int count, Allocation destination, ulong destinationOffset)
    {
        long expertBytes = b.Bytes / experts;
        var source = b.Weight!.Source;
        if (source.TryGetPointer() != 0)
        {
            uploader.UploadRange(b, first * expertBytes, count * expertBytes, destination, destinationOffset);
            return;
        }

        for (int e = 0; e < count; e++)
        {
            uploader.UploadHost((byte*)WeightSourceMemory.PartPointer(source, first + e, experts), expertBytes, destination, destinationOffset + (ulong)(e * expertBytes));
        }
    }

    /// <summary>
    /// Imports the slots of the expert cache (<see cref="CompileOptions.DiskExperts"/>), now and whenever the store lays them out again, so that
    /// the copies read them directly; slots the pinned-memory limit or the driver refuses are copied through staging.
    /// </summary>
    private void ImportExpertCache()
    {
        var imports = _dev.HostImports;
        _options.DiskExperts!.PinFor(_dev, (start, bytes) => imports is not null && !_dev.IsDisposed && imports.TryImport((byte*)start, bytes, committed: true),
            start => imports!.Release((byte*)start));
    }

    /// <summary>
    /// Queues the copies of the selected experts (<see cref="SparseExpertSelection.Selected"/>) of every bank into their slots, from the
    /// imported pages, on the device queue (the execution submitted next runs after them).
    /// </summary>
    private void CopySelectedExperts()
    {
        var selected = _sparseSelection!.Selected;
        lock (_dev.StreamLock)
        {
            var uploader = _dev.StreamUploader(1);
            foreach (var (b, expertBytes) in _sparseWeights)
            {
                for (int slot = 0; slot < selected.Count; slot++)
                {
                    // Runs of consecutive experts go in one copy.
                    int run = 1;
                    while (slot + run < selected.Count && selected[slot + run] == selected[slot] + run)
                    {
                        run++;
                    }

                    UploadExperts(uploader, b, (int)(b.Bytes / expertBytes), selected[slot], run, _alloc[b], (ulong)(slot * expertBytes));
                    slot += run - 1;
                }
            }

            uploader.Submit();
        }
    }

    /// <summary>What a buffer holds, for out-of-memory messages.</summary>
    private static string Purpose(BufferDecl buffer) => $"{buffer.Kind.ToString().ToLowerInvariant()} buffer {buffer.Name}";

    private VkCommandBuffer AllocCb()
    {
        var ai = new VkCommandBufferAllocateInfo { commandPool = _pool, level = VkCommandBufferLevel.Primary, commandBufferCount = 1 };
        VkCommandBuffer cb;
        _dev.CheckDevice(_dev.Api.vkAllocateCommandBuffers(&ai, &cb));
        return cb;
    }

    private void FreeCb(VkCommandBuffer cb) => _dev.Api.vkFreeCommandBuffers(_pool, 1, &cb);

    /// <summary>
    /// Waits for the last <see cref="TryCopyInputFrom"/> copy, if one is still held, and frees its command buffer. Called before the next copy,
    /// before the host writes this segment's upload staging (<see cref="SetInput"/>) and at disposal.
    /// </summary>
    private void ReleaseInputCopy()
    {
        if (_inputCopyCb == VkCommandBuffer.Null)
        {
            return;
        }

        var fence = _inputCopyFence;
        _dev.CheckDevice(_dev.Api.vkWaitForFences(1, &fence, true, ulong.MaxValue));
        FreeCb(_inputCopyCb);
        _inputCopyCb = VkCommandBuffer.Null;
    }

    /// <summary>Frees the transfer-queue download of recording <paramref name="key"/>, if it has one.</summary>
    private void FreeDownload(string key)
    {
        if (_downloads.Remove(key, out var cb))
        {
            _dev.Api.vkFreeCommandBuffers(_transferPool, 1, &cb);
        }
    }

    /// <summary>Frees every transfer-queue download.</summary>
    private void FreeDownloads()
    {
        foreach (var key in _downloads.Keys.ToList())
        {
            FreeDownload(key);
        }
    }

    private void FreeCbs(VkCommandBuffer[] cbs)
    {
        foreach (var cb in cbs)
        {
            FreeCb(cb);
        }
    }

    // ---- weights ---------------------------------------------------------------------------
    private void UploadWeights()
    {
        // Shared weights another compilation holds are uploaded by that one. A cancelled or failed upload leaves this segment's
        // filling leases unfilled; disposing the segment (the constructor does on any exception) marks them failed, so other
        // holders waiting for them throw instead of hanging, and the next acquirer allocates and fills a fresh buffer.
        // The banks and tables of a sparse compilation are copied in at every execution.
        var weights = _program.Buffers.Where(b => b.Kind == BufferKind.Weight && (!_leases.TryGetValue(b, out var l) || l.MustFill)
            && _sparseWeights.All(w => w.Buffer != b)).ToList();
        var ct = _options.CancellationToken;
        if (weights.Count > 0)
        {
            long largestRow = weights.Where(b => b.Repack != WeightRepack.None).Select(b => WeightRepacker.RowBytes(b.Repack, b.RepackRowElements)).DefaultIfEmpty(1).Max();
            using var uploader = new WeightUploader(_dev, _pool, weights.Sum(b => b.Bytes), largestRow, DiagnosticSwitches.TimingLog(_options));
            var materialized = WeightMaterialization.Start(weights, ct);
            var progress = new LoadProgressCounter(_options.Progress, LoadStage.Uploading, weights.Sum(b => b.Bytes), _dev.Info.Name);
            try
            {
                foreach (var buffer in weights)
                {
                    // A cancelled upload still completes the copies in flight before the staging buffers are released.
                    if (ct.IsCancellationRequested)
                    {
                        break;
                    }

                    uploader.Upload(buffer, _alloc[buffer]);
                    materialized.Uploaded(buffer);
                    progress.Add(buffer.Bytes);
                }

                uploader.Complete();
                ct.ThrowIfCancellationRequested();
            }
            finally
            {
                materialized.Wait(ct);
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

    /// <summary>Device layout of a weight buffer in <see cref="WeightBufferKey"/>: empty for the bytes as stored, else the repack.</summary>
    private static string LayoutName(BufferDecl b) => b.Repack == WeightRepack.None ? "" : $"vulkan:{b.Repack}:{b.RepackRowElements}";

    /// <summary>Takes the buffer of <paramref name="b"/> from the arena <paramref name="key"/> of <paramref name="scope"/> on the device; returns the bytes newly allocated.</summary>
    private long ShareArena(VulkanDevice dev, object scope, string key, BufferDecl b, ulong size)
    {
        var arenas = dev.SharedArenas.GetOrCreateValue(scope);
        if (!arenas.TryGetValue(key, out var arena))
        {
            arenas[key] = arena = new SharedArena<Allocation>();
        }

        var sharedArena = arena.Acquire((long)size, n => dev.Memory.Allocate((ulong)n, MemoryUsage.Device, Purpose(b)), dev.Memory.Free, out bool allocated);
        _sharedArenas[b] = sharedArena;
        _alloc[b] = sharedArena.Buffer;
        return allocated ? (long)size : 0;
    }

    /// <summary>Places <paramref name="b"/> at <paramref name="offset"/> of the memory of <see cref="CompileOptions.SegmentIo"/>; returns the bytes newly allocated.</summary>
    private long ShareSegmentIo(BufferDecl b, long offset)
    {
        var io = _options.SegmentIo!;
        long added = ShareArena(_dev, _options.StateScope!, $"segment-io{io.DeviceSlot}", b, (ulong)io.Bytes);
        _alloc[b] = View(_alloc[b], (ulong)offset, (ulong)Math.Max(16, b.Bytes));
        return added;
    }

    private static Allocation View(Allocation whole, ulong offset, ulong size) => new()
    {
        Buffer = whole.Buffer,
        Offset = whole.Offset + offset,
        Size = size,
        Address = whole.Address + offset,
        Mapped = whole.Mapped == null ? null : whole.Mapped + offset,
        Block = whole.Block,
        Coherent = whole.Coherent,
    };

    /// <summary>
    /// The staging memory of <paramref name="b"/>. A buffer in the shared memory of <see cref="CompileOptions.SegmentIo"/> takes its range of
    /// an upload or readback memory of the same layout on first use (values that stay on the device need none).
    /// </summary>
    private Allocation Staging(BufferDecl b)
    {
        if (_staging.TryGetValue(b, out var staging))
        {
            return staging;
        }

        var io = _options.SegmentIo!;
        bool upload = b.Kind == BufferKind.Input;
        string key = $"segment-io{io.DeviceSlot}-{(upload ? "upload" : "readback")}";
        var arenas = _dev.SharedArenas.GetOrCreateValue(_options.StateScope!);
        if (!arenas.TryGetValue(key, out var arena))
        {
            arenas[key] = arena = new SharedArena<Allocation>();
        }

        var memory = arena.Acquire(io.Bytes, n => _dev.Memory.Allocate((ulong)n, upload ? MemoryUsage.Upload : MemoryUsage.Readback,
            $"{(upload ? "upload" : "readback")} staging of segment inputs and outputs"), _dev.Memory.Free, out _);
        _sharedStaging[b] = memory;
        return _staging[b] = View(memory.Buffer, (ulong)_segmentIo[b].Offset, (ulong)Math.Max(16, b.Bytes));
    }

    /// <inheritdoc />
    /// <remarks>
    /// The copy runs through the device's staging buffers on a worker thread, while the caller runs the segment before this one. Experts on
    /// disk are copied on the calling thread, which waits for their reads (no two layers take the expert cache's slots at once).
    /// </remarks>
    public void BeginStreaming()
    {
        if (_streamedWeights.Count > 0 && _streaming is null && !WeightsResident)
        {
            CopyDiskExperts([], selected: false);
            _streaming = OnlyDiskBanks ? Task.CompletedTask : Task.Run(CopyStreamedWeights);
        }
    }

    /// <summary>Whether every streamed weight is an expert bank on disk.</summary>
    private bool OnlyDiskBanks => _streamedWeights.Count == _streamedDisk.Count;

    /// <inheritdoc />
    /// <remarks>True when an expert bank of the streamed weights is stored as is in mapped memory or on disk (its experts are copied apart).</remarks>
    public bool StreamsSelectedExperts => _sparse is null && (_streamedBanks.Count > 0 || _streamedDisk.Count > 0);

    /// <inheritdoc />
    /// <remarks>
    /// The selection is taken (and experts on disk are copied) on the calling thread; the copy runs on a worker thread, as
    /// <see cref="BeginStreaming()"/>'s.
    /// </remarks>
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

        _streaming = Task.Run(() => CopyStreamedWeights(used));
    }

    /// <summary>
    /// Fills the banks on disk (<see cref="_streamedDisk"/>) with the experts a pass selects from the expert cache's slots
    /// (<see cref="StreamedDiskBanks.Fill"/>), waiting for each chunk's copies.
    /// </summary>
    private void CopyDiskExperts(ReadOnlySpan<int> expertIds, bool selected)
    {
        if (_streamedDisk.Count == 0)
        {
            return;
        }

        WaitForStreamedMemory();
        var timer = Stopwatch.StartNew();
        long bytes = 0;
        var (_, mostExperts) = StreamedDiskBanks.Fill(_options.DiskExperts!, _streamedDisk, expertIds, selected, (bank, experts) => bytes += CopyDiskChunk(bank, experts));

        if (DiagnosticSwitches.TimingLog(_options) is { } timingLog)
        {
            bool imported = _streamedDisk.TrueForAll(b => _options.DiskExperts!.IsPinnedFor(_dev, b.Tensor));
            timingLog($"[stream] segment {Segment.Index}: {bytes / 1e9:F2} GB in {timer.Elapsed.TotalMilliseconds:F1} ms, "
                + $"{mostExperts} experts of {_streamedDisk.Max(b => b.Tensor.Experts)}, {_streamedDisk.Count} banks from the expert cache{(imported ? "" : " (staged)")}");
        }
    }

    /// <summary>Waits for the last streamed segment of the streamed-weight memory, which may still read it (its outputs forwarded on the device).</summary>
    private void WaitForStreamedMemory()
    {
        if (_dev.PendingShared is { } previous && previous._streamedWeights.Count > 0 && previous._options.StreamBuffer == _options.StreamBuffer)
        {
            previous.WaitForCompletion();
        }
    }

    /// <summary>
    /// Copies <paramref name="experts"/> of a bank on disk from their cache slots (<see cref="StreamedDiskBank{TBuffer}.Slots"/>, held by the
    /// caller) to their places in the bank and waits for the copies; returns the bytes.
    /// </summary>
    private long CopyDiskChunk(StreamedDiskBank<BufferDecl> bank, int[] experts)
    {
        long expertBytes = bank.Buffer.Bytes / bank.Tensor.Experts;
        lock (_dev.StreamLock)
        {
            var uploader = _dev.StreamUploader(1);
            foreach (int e in experts)
            {
                uploader.UploadHost((byte*)bank.Slots[e], expertBytes, _alloc[bank.Buffer], (ulong)(e * expertBytes));
            }

            uploader.Complete();
        }

        return experts.Length * expertBytes;
    }

    /// <inheritdoc />
    /// <remarks>
    /// The start is the bank's device address (buffer device addresses are unique on the device): the streamed compilations of a graph share
    /// one arena per weight rank, so two layers' banks of the same rank start at the same address and those of different ranks never overlap.
    /// </remarks>
    public IReadOnlyList<(ulong Start, long ExpertBytes)> DiskBankRanges => _streamedDisk.Count > 0 && OnlyDiskBanks
        ? [.. _streamedDisk.Select(d => (_alloc[d.Buffer].Address, d.Buffer.Bytes / d.Tensor.Experts))]
        : [];

    /// <inheritdoc />
    public int DiskBankExperts => _streamedDisk.Count > 0 ? _streamedDisk[0].Tensor.Experts : 0;

    /// <inheritdoc />
    /// <remarks>Bank by bank, a chunk of the cache at a time (<see cref="ExpertStore.ChunkExperts"/>), each chunk held while it is copied.</remarks>
    public void FillDiskExperts(ReadOnlySpan<int> experts)
    {
        var store = _options.DiskExperts!;
        int[] all = experts.ToArray();
        WaitForStreamedMemory();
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

    private bool _weightsResident;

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
            CopyDiskExperts([], selected: false);
            CopyStreamedWeights();
        }
        else
        {
            streaming.GetAwaiter().GetResult();
        }
    }

    /// <summary>Copies the streamed weights that are not on disk into their shared buffers (<see cref="CompileOptions.StreamWeights"/>) and waits for the copies.</summary>
    private void CopyStreamedWeights() => CopyStreamedWeights(null);

    /// <summary>
    /// Copies the streamed weights that are not on disk into their shared buffers and waits for the copies: with <paramref name="usedExperts"/>, of the expert banks
    /// (<see cref="_streamedBanks"/>) only the experts it marks, in runs of consecutive experts at their places in the bank.
    /// </summary>
    private void CopyStreamedWeights(bool[]? usedExperts)
    {
        long total = 0;
        long largestRow = _streamedWeights.Where(b => b.Repack != WeightRepack.None).Select(b => WeightRepacker.RowBytes(b.Repack, b.RepackRowElements)).DefaultIfEmpty(1).Max();
        var timer = Stopwatch.StartNew();
        lock (_dev.StreamLock)
        {
            var uploader = _dev.StreamUploader(largestRow);
            foreach (var buffer in _streamedWeights)
            {
                if (_streamedDisk.Exists(d => d.Buffer == buffer))
                {
                    continue;
                }

                if (!_streamedBanks.TryGetValue(buffer, out int experts) || usedExperts is null && buffer.Weight!.Source.TryGetPointer() != 0)
                {
                    uploader.Upload(buffer, _alloc[buffer]);
                    total += buffer.Bytes;
                    continue;
                }

                long expertBytes = buffer.Bytes / experts;
                if (usedExperts is null)
                {
                    // A piece of rows of every expert (#768), read expert by expert from the mapped bank.
                    UploadExperts(uploader, buffer, experts, 0, experts, _alloc[buffer], 0);
                    total += buffer.Bytes;
                    continue;
                }

                for (int e = 0; e < experts; e++)
                {
                    int run = 0;
                    while (e + run < experts && usedExperts[e + run])
                    {
                        run++;
                    }

                    if (run > 0)
                    {
                        UploadExperts(uploader, buffer, experts, e, run, _alloc[buffer], (ulong)(e * expertBytes));
                        total += run * expertBytes;
                        e += run;
                    }
                }
            }

            uploader.Complete();
        }

        if (DiagnosticSwitches.TimingLog(_options) is { } timingLog)
        {
            string selected = usedExperts is null ? "" : $", {usedExperts.Count(u => u)} experts of {usedExperts.Length} selected";
            timingLog($"[stream] segment {Segment.Index}: {total / 1e9:F2} GB in {timer.Elapsed.TotalMilliseconds:F1} ms{selected}");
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

        _dev.ThrowIfDisposed();
        WaitForCompletion();
        ReleaseInputCopy();
        if (_sparse is { } sparse && value == sparse.Ids)
        {
            data = _sparseSelection!.Remap(data);
        }

        if (_segmentIo.ContainsKey(r.Buffer) && _dev.PendingShared is { } pending && pending != this)
        {
            // Its range of the shared staging memory may hold an input the other segment is still uploading.
            pending.WaitForCompletion();
        }

        var a = Staging(r.Buffer);
        if ((ulong)data.Length > a.Size - (ulong)r.ByteOffset)
        {
            throw new ArgumentException($"Input {value.Name}: {data.Length} bytes exceeds the compiled maximum ({r.Buffer.Bytes}). Increase CompileOptions.MaxTokens.");
        }

        data.CopyTo(new Span<byte>(a.Mapped + r.ByteOffset, data.Length));
    }

    /// <inheritdoc />
    /// <remarks>
    /// The input's device buffer is then filled by a device-to-device copy from the producer's output buffer at the start of the
    /// command buffer. Both segments must run on the same device; the run submits them one after the other.
    /// </remarks>
    public bool TryForwardFrom(Value input, ICompiledSegment producer)
    {
        if (producer is not VulkanSegment source || source._dev != _dev
            || !_program.InputRefs.TryGetValue(input, out var r) || !source._program.OutputRefs.TryGetValue(input, out var o))
        {
            return false;
        }

        _forwarded[r.Buffer] = (source._alloc[o.Buffer], o.ByteOffset - r.ByteOffset);
        foreach (var cbs in _recorded.Values)
        {
            FreeCbs(cbs);
        }

        _recorded.Clear();
        _lastUse.Clear();
        FreeDownloads();
        return true;
    }

    /// <inheritdoc />
    /// <remarks>
    /// One <c>vkCmdCopyBuffer</c> from the producer's device output buffer into this segment's upload staging of the input, submitted after
    /// both segments' pending work. The input takes the bytes where <see cref="SetInput"/> would have written them: the recorded command
    /// buffers upload the staging memory at the start of each execution, so they stay as recorded (#1425). That still saves the host round
    /// trip (the producer's download, two CPU copies of the bytes). Where the upload memory is device-local (resizable BAR) the staging is
    /// video memory, so the bytes never cross the bus; a copy straight into the input's device buffer was no faster (#1496).
    /// <para>
    /// The copy is not waited for (#1496: a 4 KB copy waited for took 0.6-0.8 ms on the RTX 4090, ~0.2 ms of a 42 MB one were the copy):
    /// both segments submit to the device's one queue, and the copy's barriers order it after the work submitted before it and before every
    /// command submitted after it, so the producer's next execution cannot overwrite the rows first and this segment's next execution reads
    /// them. The host waits for it (<see cref="ReleaseInputCopy"/>) before it writes this segment's staging itself or copies again.
    /// </para>
    /// </remarks>
    public bool TryCopyInputFrom(Value input, long inputByteOffset, ICompiledSegment producer, Value output, long outputByteOffset, long bytes)
    {
        if (producer is not VulkanSegment source || source._dev != _dev || (_sparse is { } sparse && input == sparse.Ids)
            || !_program.InputRefs.TryGetValue(input, out var r) || !source._program.OutputRefs.TryGetValue(output, out var o)
            || _forwarded.ContainsKey(r.Buffer) || !source._alloc.TryGetValue(o.Buffer, out var from)
            || inputByteOffset < 0 || outputByteOffset < 0 || bytes < 0
            || (ulong)(r.ByteOffset + inputByteOffset + bytes) > Staging(r.Buffer).Size
            || (ulong)(o.ByteOffset + outputByteOffset + bytes) > from.Size)
        {
            return false;
        }

        if (bytes == 0)
        {
            return true;
        }

        _dev.ThrowIfDisposed();
        source.WaitForCompletion();
        WaitForCompletion();
        if (_segmentIo.ContainsKey(r.Buffer) && _dev.PendingShared is { } pending && pending != this)
        {
            // Its range of the shared staging memory may hold an input the other segment is still uploading (as in SetInput).
            pending.WaitForCompletion();
        }

        var to = Staging(r.Buffer);
        ReleaseInputCopy();
        var cb = AllocCb();
        var begin = new VkCommandBufferBeginInfo { flags = VkCommandBufferUsageFlags.OneTimeSubmit };
        _dev.CheckDevice(_dev.Api.vkBeginCommandBuffer(cb, &begin));
        Barrier(cb, VkPipelineStageFlags.AllCommands, VkAccessFlags.MemoryWrite, VkPipelineStageFlags.Transfer, VkAccessFlags.TransferRead | VkAccessFlags.TransferWrite);
        var region = new VkBufferCopy
        {
            srcOffset = from.Offset + (ulong)(o.ByteOffset + outputByteOffset),
            dstOffset = to.Offset + (ulong)(r.ByteOffset + inputByteOffset),
            size = (ulong)bytes,
        };
        _dev.Api.vkCmdCopyBuffer(cb, from.Buffer, to.Buffer, 1, &region);
        Barrier(cb, VkPipelineStageFlags.Transfer, VkAccessFlags.TransferWrite, VkPipelineStageFlags.AllCommands | VkPipelineStageFlags.Host,
            VkAccessFlags.MemoryRead | VkAccessFlags.HostRead | VkAccessFlags.HostWrite);

        _dev.CheckDevice(_dev.Api.vkEndCommandBuffer(cb));
        var fence = _inputCopyFence;
        if (fence == VkFence.Null)
        {
            var fci = new VkFenceCreateInfo();
            _dev.CheckDevice(_dev.Api.vkCreateFence(&fci, null, &fence));
            _inputCopyFence = fence;
        }
        else
        {
            _dev.CheckDevice(_dev.Api.vkResetFences(1, &fence));
        }

        try
        {
            _dev.Submit(cb, fence);
        }
        catch
        {
            FreeCb(cb);
            throw;
        }

        _inputCopyCb = cb;
        return true;
    }

    /// <inheritdoc />
    public void GetOutput(Value value, Span<byte> destination) => GetOutput(value, 0, destination);

    /// <inheritdoc />
    public void GetOutput(Value value, long byteOffset, Span<byte> destination)
    {
        _dev.ThrowIfDisposed();
        WaitForCompletion();
        var r = _program.OutputRefs[value];
        var a = Staging(r.Buffer);
        byte* source = a.Mapped + r.ByteOffset + byteOffset;
        if (destination.Length < ParallelReadMinBytes)
        {
            new ReadOnlySpan<byte>(source, destination.Length).CopyTo(destination);
            return;
        }

        fixed (byte* target = destination)
        {
            ParallelCopy(source, target, destination.Length);
        }
    }

    /// <summary>Outputs from this size are read from the staging memory by several threads (<see cref="ParallelCopy"/>).</summary>
    private const int ParallelReadMinBytes = 4 << 20;

    /// <summary>Bytes each thread of a parallel read copies at least.</summary>
    private const int ParallelReadChunkBytes = 1 << 20;

    /// <summary>
    /// Copies <paramref name="length"/> bytes of mapped staging memory in parallel chunks. One thread read the host-cached staging
    /// memory the GPU had just written at about 4 GB/s (EPYC host, NVIDIA driver: segformer-b0's 79 MB output at batch 8 took
    /// 19 ms); several threads together reach the memory bandwidth (2.4 ms).
    /// </summary>
    private static void ParallelCopy(byte* source, byte* target, int length)
    {
        int chunks = Math.Min(Math.Min(Environment.ProcessorCount, 16), length / ParallelReadChunkBytes);
        long per = ((long)length + chunks - 1) / chunks;
        nint src = (nint)source;
        nint dst = (nint)target;
        Parallel.For(0, chunks, i =>
        {
            long start = i * per;
            long count = Math.Min(per, length - start);
            Buffer.MemoryCopy((byte*)(src + (nint)start), (byte*)(dst + (nint)start), count, count);
        });
    }

    // ---- execution ---------------------------------------------------------------------------
    /// <inheritdoc />
    public void Execute(RunParameters parameters) => Execute(parameters, s_noSkips);

    private static readonly HashSet<Value> s_noSkips = [];

    /// <inheritdoc />
    /// <remarks>Each distinct set of skipped outputs gets its own recorded command buffer (without their staging copies).</remarks>
    public void Execute(RunParameters parameters, IReadOnlySet<Value> skipDownloads)
    {
        _dev.ThrowIfDisposed();
        WaitForCompletion();
        if (_sharedArenas.Count > 0)
        {
            // Another segment of the device may still run on the same shared buffers.
            if (_dev.PendingShared is { } previous && previous != this)
            {
                previous.WaitForCompletion();
            }

            _dev.PendingShared = this;
        }

        if (_streamedWeights.Count > 0)
        {
            StreamWeights();
        }

        if (_sparse is not null)
        {
            CopySelectedExperts();
        }

        var rt = _staging[_program.RuntimeBuffer];
        var slots = new Span<uint>(rt.Mapped, 64);
        foreach (var (name, slot) in _program.ScalarSlots)
        {
            slots[slot] = parameters.Scalars.TryGetValue(name, out var v) ? (uint)v
                : throw new ArgumentException($"Runtime scalar '{name}' not provided.");
        }

        var bindings = new Bindings(_program.RecordingSymbols(parameters, _options));
        ExecuteBound(bindings, skipDownloads);
        PublishProducedSymbols(parameters);
    }

    /// <summary>Reads back the data-dependent counts computed by the execution and binds them for the later segments and the caller.</summary>
    private void PublishProducedSymbols(RunParameters parameters)
    {
        foreach (var (symbol, slot) in _program.ProducedSymbols)
        {
            int count = *(int*)(_staging[slot.Buffer].Mapped + slot.ByteOffset);
            parameters.Symbols[symbol] = Math.Clamp(count, 0, _options.Bound(symbol));
        }
    }

    private void ExecuteBound(Bindings bindings, IReadOnlySet<Value> skipDownloads)
    {
        if (Profile)
        {
            ExecuteProfiled(bindings, skipDownloads);
            return;
        }
        var key = RecordingKey(bindings, skipDownloads);
        if (_dev.SubmissionBudgetMs > 0)
        {
            ExecuteBudgeted(key, bindings, skipDownloads);
            return;
        }
        long recordStart = Stopwatch.GetTimestamp();
        bool recorded = !_recorded.ContainsKey(key);
        var cbs = Recording(key, bindings, skipDownloads);
        double recordMs = recorded ? Stopwatch.GetElapsedTime(recordStart).TotalMilliseconds : 0;
        long submitStart = Stopwatch.GetTimestamp();
        _lastUse[key] = ++_useClock;
        var fence = _fence;
        _dev.CheckDevice(_dev.Api.vkResetFences(1, &fence));
        if (_downloads.TryGetValue(key, out var download))
        {
            _dev.SubmitWithDownload(cbs, _computeDone, download, fence);
        }
        else
        {
            _dev.Submit(cbs, fence);
        }

        _pendingTimings = new SegmentRunTimings(0, recordMs, Stopwatch.GetElapsedTime(submitStart).TotalMilliseconds, 0, recorded, true);
        _pending = true;
        if (_program.ProducedSymbols.Count > 0)
        {
            WaitForCompletion();   // the counts are read back now
        }
    }

    /// <summary>The key of the recording for these bindings and skipped downloads.</summary>
    private string RecordingKey(Bindings bindings, IReadOnlySet<Value> skipDownloads)
    {
        var key = string.Join(",", _program.Symbols.Select(s => $"{s}={bindings[s]}"));
        if (skipDownloads.Count > 0)
        {
            key += " skip:" + string.Join(",", skipDownloads.Select(v => v.Id).Order());
        }

        return key;
    }

    /// <summary>The recorded command buffers of <paramref name="key"/>, recording them first when they are not cached.</summary>
    private VkCommandBuffer[] Recording(string key, Bindings bindings, IReadOnlySet<Value> skipDownloads)
    {
        if (_recorded.TryGetValue(key, out var cbs))
        {
            return cbs;
        }

        _program.CheckWithinCompiledBounds(bindings, _options);
        EvictOldestRecording();
        long recordStart = System.Diagnostics.Stopwatch.GetTimestamp();
        bool transfer = UsesTransferQueue(bindings, skipDownloads);
        cbs = RecordStep(key, bindings, transfer ? AllOutputs : skipDownloads);
        if (transfer)
        {
            _downloads[key] = RecordDownload(bindings, skipDownloads);
        }

        _recorded[key] = cbs;
        if (DiagnosticSwitches.Trace)
        {
            Console.Error.WriteLine($"[vk] recorded {key} in {System.Diagnostics.Stopwatch.GetElapsedTime(recordStart).TotalMilliseconds:F1} ms ({_recorded.Count} recordings)");
        }

        return cbs;
    }

    /// <inheritdoc />
    /// <remarks>Records the step's command buffers (kept like those of executed steps, least recently used first out).</remarks>
    public void Prepare(RunParameters parameters, IReadOnlySet<Value> skipDownloads)
    {
        _dev.ThrowIfDisposed();
        if (Profile || _dev.SubmissionBudgetMs > 0)
        {
            return;
        }

        var bindings = new Bindings(_program.RecordingSymbols(parameters, _options));
        var key = RecordingKey(bindings, skipDownloads);
        if (!_recorded.ContainsKey(key))
        {
            Recording(key, bindings, skipDownloads);
            _lastUse[key] = ++_useClock;
        }
    }

    /// <summary>
    /// Records one whole step (timestamps, input copies, every launch, output copies) into new command buffers, one per
    /// <see cref="MaxLaunchesPerCommandBuffer"/> launches, to be submitted together in order.
    /// </summary>
    private VkCommandBuffer[] RecordStep(string key, Bindings bindings, IReadOnlySet<Value> skipDownloads)
    {
        var recordTimer = Stopwatch.StartNew();
        long pipelineTicksBefore = _dev.PipelineTicks;
        int pipelinesBefore = _dev.PipelinesCreated;
        var launches = _program.Launches;
        int count = Math.Max(1, (launches.Count + MaxLaunchesPerCommandBuffer - 1) / MaxLaunchesPerCommandBuffer);
        var cbs = new VkCommandBuffer[count];
        for (int i = 0; i < count; i++)
        {
            var cb = AllocCb();
            cbs[i] = cb;
            var beginInfo = new VkCommandBufferBeginInfo();
            _dev.CheckDevice(_dev.Api.vkBeginCommandBuffer(cb, &beginInfo));
            if (i == 0)
            {
                if (_dev.Timestamps)
                {
                    _dev.Api.vkCmdResetQueryPool(cb, _stepPool, 0, 2);
                    _dev.Api.vkCmdWriteTimestamp(cb, VkPipelineStageFlags.TopOfPipe, _stepPool, 0);
                }

                RecordInputCopies(cb, bindings);
            }
            else
            {
                // The previous command buffer's launches must finish before this one's read their results.
                Barrier(cb, VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderWrite,
                    VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderRead | VkAccessFlags.ShaderWrite);
            }

            int start = i * MaxLaunchesPerCommandBuffer;
            Record(cb, Slice(launches, start, MaxLaunchesPerCommandBuffer), bindings, firstIndex: start);
            if (i == count - 1)
            {
                RecordOutputCopies(cb, bindings, skipDownloads);
                if (_dev.Timestamps)
                {
                    _dev.Api.vkCmdWriteTimestamp(cb, VkPipelineStageFlags.BottomOfPipe, _stepPool, 1);
                }
            }

            _dev.CheckDevice(_dev.Api.vkEndCommandBuffer(cb));
        }

        if (DiagnosticSwitches.TimingLog(_options) is { } timingLog)
        {
            double pipelineMs = (double)(_dev.PipelineTicks - pipelineTicksBefore) / Stopwatch.Frequency * 1000;
            timingLog($"[load] record {key}: {recordTimer.ElapsedMilliseconds} ms in {count} command buffer(s), of which {_dev.PipelinesCreated - pipelinesBefore} pipelines {pipelineMs:F0} ms");
        }

        return cbs;
    }

    private static IReadOnlyList<KernelLaunch> Slice(IReadOnlyList<KernelLaunch> launches, int start, int count)
        => start == 0 && launches.Count <= count ? launches : launches.Skip(start).Take(count).ToList();

    /// <summary>
    /// Keeps the recording cache bounded: data-dependent symbols (e.g. a detection count) can take a new value on every run, and
    /// each distinct binding is recorded once. The least recently submitted recording is freed when the cache is full.
    /// </summary>
    private void EvictOldestRecording()
    {
        if (_recorded.Count < MaxRecordings)
        {
            return;
        }

        var oldest = _lastUse.MinBy(u => u.Value).Key;
        _lastUse.Remove(oldest);
        FreeCbs(_recorded[oldest]);
        _recorded.Remove(oldest);
        FreeDownload(oldest);
    }

    private void ExecuteProfiled(Bindings bindings, IReadOnlySet<Value> skipDownloads)
    {
        var names = new string[_program.Launches.Count];
        var ms = MeasureLaunches(bindings, skipDownloads, _dev.SubmissionBudgetMs > 0 ? CalibrationChunk : MaxLaunchesPerCommandBuffer, onLaunch: (i, l, v) =>
        {
            var parts = l.Name.Split(' ');
            names[i] = DiagnosticSwitches.ProfileDetail
                ? $"{l.Name} {v.Kernel.EntryPoint}"
                : $"{parts[0]}{(parts.Length > 2 ? " " + string.Join(" ", parts[2..]) : "")} {v.Kernel.EntryPoint} T={string.Join(",", _program.Symbols.Select(s => bindings[s]))}";
        });
        for (int i = 0; i < names.Length; i++)
        {
            if (names[i] is null)
            {
                continue;
            }

            ProfileData[names[i]] = ProfileData.TryGetValue(names[i], out var entry)
                ? (entry.Ms + ms[i], entry.Count + 1, Math.Min(entry.MinMs, ms[i]))
                : (ms[i], 1, ms[i]);
        }
    }

    /// <summary>
    /// Runs the whole program (input copies, every launch, output copies) with a GPU timestamp after each dispatch, in submissions
    /// of at most <paramref name="chunk"/> launches, and returns the GPU time of each launch in ms (0 for skipped ones).
    /// </summary>
    /// <param name="bindings">Symbol values.</param>
    /// <param name="skipDownloads">Outputs not downloaded.</param>
    /// <param name="chunk">Launches per submission (the first one's with <paramref name="ramp"/>).</param>
    /// <param name="ramp">
    /// Calibration of a budgeted execution: each next submission takes twice the launches while the last one ran below <see cref="RampGrow"/> of the
    /// submission budget, and half of them above <see cref="RampShrink"/> of it (<see cref="NextChunk(int, double, double)"/>).
    /// </param>
    /// <param name="onLaunch">Called with each recorded launch.</param>
    private double[] MeasureLaunches(Bindings bindings, IReadOnlySet<Value> skipDownloads, int chunk, bool ramp = false, Action<int, KernelLaunch, KernelVariant>? onLaunch = null)
    {
        _lastMeasureSubmissions = 0;
        if (!_dev.Timestamps)
        {
            return MeasureLaunchesOnHost(bindings, skipDownloads, chunk, ramp, onLaunch);
        }

        var api = _dev.Api;
        var launches = _program.Launches;
        var result = new double[launches.Count];
        double tick = _dev.Phys.TimestampPeriod * 1e-6;
        _dev.Immediate(cb => RecordInputCopies(cb, bindings));
        for (int start = 0, count; start < launches.Count; start += count)
        {
            count = Math.Min(chunk, launches.Count - start);
            var slice = launches.Skip(start).Take(count).ToList();
            _lastMeasureSubmissions++;
            if (DiagnosticSwitches.Trace)
            {
                Console.Error.WriteLine($"[vk] launches {start}..{start + count - 1}: {string.Join(" | ", slice.Select(l => l.Name))}");
            }

            uint n = (uint)count + 1;
            var qci = new VkQueryPoolCreateInfo { queryType = VkQueryType.Timestamp, queryCount = n };
            VkQueryPool created;
            api.vkCreateQueryPool(&qci, null, &created).CheckResult();
            var pool = created;
            try
            {
                int s0 = start;
                _dev.Immediate(cb =>
                {
                    api.vkCmdResetQueryPool(cb, pool, 0, n);
                    Record(cb, slice, bindings, (i, l, v) =>
                    {
                        if (i < 0)
                        {
                            api.vkCmdWriteTimestamp(cb, VkPipelineStageFlags.ComputeShader, pool, 0);
                            return;
                        }
                        api.vkCmdWriteTimestamp(cb, VkPipelineStageFlags.ComputeShader, pool, (uint)i + 1);
                        if (v is not null)
                        {
                            onLaunch?.Invoke(s0 + i, l, v);
                        }
                    }, firstIndex: s0);
                });
                var ts = new ulong[n];
                fixed (ulong* t = ts)
                {
                    _dev.CheckDevice(api.vkGetQueryPoolResults(pool, 0, n, (nuint)(n * 8), t, 8, VkQueryResultFlags.Bit64 | VkQueryResultFlags.Wait));
                }

                double chunkMs = 0;
                for (int i = 0; i < count; i++)
                {
                    result[start + i] = (ts[i + 1] - ts[i]) * tick;
                    chunkMs += result[start + i];
                }

                if (ramp)
                {
                    chunk = NextChunk(chunk, chunkMs);
                }

                if (DiagnosticSwitches.Trace)
                {
                    for (int i = 0; i < count; i++)
                    {
                        if (result[start + i] > 50)
                        {
                            Console.Error.WriteLine($"[vk]   {slice[i].Name}: {result[start + i]:F0} ms");
                        }
                    }
                }
            }
            finally
            {
                api.vkDestroyQueryPool(pool, null);
            }
        }
        _dev.Immediate(cb => RecordOutputCopies(cb, bindings, skipDownloads));
        return result;
    }

    /// <summary>
    /// <see cref="MeasureLaunches"/> on a queue without timestamps: each chunk is timed on the host from submission to completion and
    /// its time spread evenly over its launches (with chunks of one launch, as in calibration, that is the launch's time plus the
    /// submission overhead).
    /// </summary>
    private double[] MeasureLaunchesOnHost(Bindings bindings, IReadOnlySet<Value> skipDownloads, int chunk, bool ramp, Action<int, KernelLaunch, KernelVariant>? onLaunch)
    {
        var launches = _program.Launches;
        var result = new double[launches.Count];
        _dev.Immediate(cb => RecordInputCopies(cb, bindings));
        for (int start = 0, count; start < launches.Count; start += count)
        {
            count = Math.Min(chunk, launches.Count - start);
            var slice = launches.Skip(start).Take(count).ToList();
            _lastMeasureSubmissions++;
            int s0 = start;
            long t0 = Stopwatch.GetTimestamp();
            _dev.Immediate(cb => Record(cb, slice, bindings, (i, l, v) =>
            {
                if (i >= 0 && v is not null)
                {
                    onLaunch?.Invoke(s0 + i, l, v);
                }
            }, firstIndex: s0));
            double ms = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            for (int i = 0; i < count; i++)
            {
                result[start + i] = ms / count;
            }

            if (ramp)
            {
                chunk = NextChunk(chunk, ms);
            }
        }

        _dev.Immediate(cb => RecordOutputCopies(cb, bindings, skipDownloads));
        return result;
    }

    // ---- budgeted execution (devices where one long submission is unsafe, see DeviceInfo.SubmissionBudgetMs) ----------------
    // The first measured submission of a calibration holds one launch: a single launch is the only unit whose cost is not yet known. Later ones grow
    // (MeasureLaunches' ramp, #2870): one submission per launch cost Nemotron ASR's 2,679-launch stream encoder ~4 s per new run shape on an RTX PRO 6000
    // with the integrated-GPU budget, and live transcription on a DGX Spark (GB10) fell 15-24 s behind real time.
    private const int CalibrationChunk = 1;

    // A calibration chunk doubles while the last one ran below this fraction of the budget, and halves above RampShrink of it.
    private const double RampGrow = 1.0 / 8;
    private const double RampShrink = 1.0 / 2;

    // Submissions of the last MeasureLaunches (the budget plan's log line).
    private int _lastMeasureSubmissions;

    /// <summary>
    /// The launches of a calibration's next submission after one of <paramref name="chunk"/> launches that ran <paramref name="ms"/>: twice as many
    /// while it was well within the budget, half as many when it took a large part of it, at most <see cref="MaxLaunchesPerCommandBuffer"/>.
    /// </summary>
    internal static int NextChunk(int chunk, double ms, double budgetMs) => ms < RampGrow * budgetMs ? Math.Min(chunk * 2, MaxLaunchesPerCommandBuffer)
        : ms > RampShrink * budgetMs ? Math.Max(1, chunk / 2)
        : chunk;

    private int NextChunk(int chunk, double ms) => NextChunk(chunk, ms, _dev.SubmissionBudgetMs);

    // A new run shape is planned from a measured shape of the same segment when no symbol grows by more than this factor (#2900); larger steps are
    // calibrated. The estimate is the measured shape's launch times times EstimateMargin * scale^2 (attention-like launches grow with the square of a
    // sequence length), refined from the real run.
    private const double MaxEstimateScale = 4;
    private const double EstimateMargin = 1.5;

    private sealed class Chunk
    {
        public int Start;
        public int End;
        public double EstMs;
        public VkCommandBuffer Cb;
    }

    private sealed class Plan
    {
        public double[] Est = [];
        public List<Chunk> Chunks = [];

        /// <summary>The values of the program's symbols this plan was built for.</summary>
        public long[] Shape = [];

        /// <summary>True while <see cref="Est"/> is extrapolated from another shape and not yet refined by a run of this one.</summary>
        public bool Estimated;

        public long LastUse;
    }

    private readonly Dictionary<string, Plan> _plans = [];
    private long _planClock;

    /// <summary>
    /// Budgeted execution: one submission (waited on) per chunk of roughly <see cref="VulkanDevice.SubmissionBudgetMs"/> of estimated GPU time.
    /// The first shape of the segment is run in small measured submissions (<see cref="MeasureLaunches"/>) and planned from its launch times; a later
    /// new shape is planned at once from the nearest measured shape (<see cref="Extrapolate"/>, scaled conservatively) and refined from the times
    /// of its own run (#2900: a calibration per new shape cost a few dozen ms per new input length here, seconds on a DGX Spark before #2870). A
    /// chunk that runs much longer than estimated (e.g. attention over a longer past) is re-estimated and split further.
    /// </summary>
    private void ExecuteBudgeted(string key, Bindings bindings, IReadOnlySet<Value> skipDownloads)
    {
        _program.CheckWithinCompiledBounds(bindings, _options);

        if (!_plans.TryGetValue(key, out var plan))
        {
            long planStart = Stopwatch.GetTimestamp();
            var shape = _program.Symbols.Select(s => bindings[s]).ToArray();
            var timingLog = DiagnosticSwitches.TimingLog(_options);
            EvictOldestPlan();
            if (DiagnosticSwitches.BudgetEstimate && Extrapolate(shape) is { } guess)
            {
                plan = BuildPlan(guess.Est, bindings, skipDownloads);
                plan.Shape = shape;
                plan.Estimated = true;
                _plans[key] = plan;
                timingLog?.Invoke($"[load] budget plan {key}: {guess.Est.Length} launches estimated from {guess.From} (x{guess.Factor:F2}), "
                    + $"{plan.Chunks.Count} chunk(s), {Stopwatch.GetElapsedTime(planStart).TotalMilliseconds:F1} ms to plan");
            }
            else
            {
                var est = MeasureLaunches(bindings, skipDownloads, CalibrationChunk, ramp: true);
                var built = BuildPlan(est, bindings, skipDownloads);
                built.Shape = shape;
                built.LastUse = ++_planClock;
                _plans[key] = built;
                LastGpuMs = est.Sum();
                timingLog?.Invoke($"[load] budget plan {key}: {est.Length} launches measured in {_lastMeasureSubmissions} submission(s), "
                    + $"{Stopwatch.GetElapsedTime(planStart).TotalMilliseconds:F1} ms wall, {LastGpuMs:F2} ms GPU, {built.Chunks.Count} chunk(s)");
                return;
            }
        }

        plan.LastUse = ++_planClock;
        double total = 0;
        bool replan = false;
        var chunkMs = new double[plan.Chunks.Count];
        for (int ci = 0; ci < plan.Chunks.Count; ci++)
        {
            var c = plan.Chunks[ci];
            var fence = _fence;
            _dev.CheckDevice(_dev.Api.vkResetFences(1, &fence));
            var cb = c.Cb;
            long t0 = Stopwatch.GetTimestamp();
            _dev.Submit(cb, fence);
            _dev.CheckDevice(_dev.Api.vkWaitForFences(1, &fence, true, ulong.MaxValue));
            double ms = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            chunkMs[ci] = ms;
            total += ms;
            if (!plan.Estimated && ms > 2 * _dev.SubmissionBudgetMs && c.End - c.Start > 1)
            {
                double f = ms / Math.Max(c.EstMs, 1e-3);
                for (int i = c.Start; i < c.End; i++)
                {
                    plan.Est[i] = plan.Est[i] > 0 ? plan.Est[i] * f : ms / (c.End - c.Start);
                }

                replan = true;
            }
        }
        LastGpuMs = total;
        if (plan.Estimated)
        {
            // The run's chunk times replace the extrapolation: each chunk's launches keep their relative estimates, scaled to the chunk's time. The
            // plan is rebuilt only when the refined estimates chunk differently (the conservative extrapolation usually over-splits long runs).
            Refine(plan.Est, plan.Chunks.Select(c => (c.Start, c.End, c.EstMs)).ToList(), chunkMs);
            plan.Estimated = false;
            int before = plan.Chunks.Count;
            int after = Chunking(plan.Est, _dev.SubmissionBudgetMs, MaxLaunchesPerCommandBuffer).Count;
            replan |= after != before;
            DiagnosticSwitches.TimingLog(_options)?.Invoke($"[load] budget plan {key} refined from its run ({total:F2} ms in {before} submission(s)): "
                + $"{plan.Est.Sum():F2} ms estimated, {after} chunk(s)");
        }

        if (replan)
        {
            foreach (var c in plan.Chunks)
            {
                FreeCb(c.Cb);
            }

            var rebuilt = BuildPlan(plan.Est, bindings, skipDownloads);
            rebuilt.Shape = plan.Shape;
            rebuilt.LastUse = plan.LastUse;
            _plans[key] = rebuilt;
        }
    }

    /// <summary>
    /// Launch times of a new shape estimated from the measured plan whose shape is nearest (<see cref="ChooseReference"/>), or null when no measured
    /// shape is close enough. The times are scaled by <see cref="EstimateMargin"/> times the square of the largest growth of a symbol; launches the
    /// reference did not run (conditional launches, time 0) take the largest time among their measured neighbours or the mean launch time.
    /// </summary>
    private (double[] Est, string From, double Factor)? Extrapolate(long[] shape)
    {
        var measured = _plans.Where(p => !p.Value.Estimated && p.Value.Shape.Length == shape.Length).ToList();
        int best = ChooseReference(shape, measured.Select(p => p.Value.Shape).ToList(), out double scale);
        if (best < 0)
        {
            return null;
        }

        var reference = measured[best];
        double factor = EstimateMargin * scale * scale;
        return (EstimateFrom(reference.Value.Est, factor), reference.Key, factor);
    }

    /// <summary>
    /// The index of the shape in <paramref name="measured"/> to estimate <paramref name="shape"/> from, or -1: the one whose largest growth factor to
    /// <paramref name="shape"/> (<paramref name="scale"/>, at least 1; a symbol that shrinks counts 1) is smallest, then the nearest in log distance.
    /// A shape where a symbol grows from 0, or by more than <see cref="MaxEstimateScale"/>, is no reference.
    /// </summary>
    internal static int ChooseReference(long[] shape, IReadOnlyList<long[]> measured, out double scale)
    {
        int best = -1;
        scale = 1;
        double bestDistance = double.MaxValue;
        for (int m = 0; m < measured.Count; m++)
        {
            double r = 1;
            double distance = 0;
            bool usable = true;
            for (int i = 0; i < shape.Length; i++)
            {
                long n = shape[i];
                long o = measured[m][i];
                if (n == o)
                {
                    continue;
                }

                distance += Math.Abs(Math.Log((n + 1.0) / (o + 1.0)));
                if (n > o)
                {
                    if (o <= 0)
                    {
                        usable = false;
                        break;
                    }

                    r = Math.Max(r, (double)n / o);
                }
            }

            if (!usable || r > MaxEstimateScale)
            {
                continue;
            }

            if (best < 0 || r < scale || (r == scale && distance < bestDistance))
            {
                best = m;
                scale = r;
                bestDistance = distance;
            }
        }

        return best;
    }

    /// <summary>The launch times <paramref name="measured"/> times <paramref name="factor"/>, with a stand-in for launches measured at 0.</summary>
    internal static double[] EstimateFrom(double[] measured, double factor)
    {
        var positive = measured.Where(v => v > 0).ToList();
        double mean = positive.Count > 0 ? positive.Average() : 0;
        var est = new double[measured.Length];
        for (int i = 0; i < measured.Length; i++)
        {
            double v = measured[i];
            if (v <= 0)
            {
                for (int j = Math.Max(0, i - 2); j <= Math.Min(measured.Length - 1, i + 2); j++)
                {
                    v = Math.Max(v, measured[j]);
                }

                v = Math.Max(v, mean);
            }

            est[i] = v * factor;
        }

        return est;
    }

    /// <summary>Scales the launch times of each chunk <c>[Start, End)</c> of estimated time <c>EstMs</c> so they sum to the chunk's measured time.</summary>
    internal static void Refine(double[] est, IReadOnlyList<(int Start, int End, double EstMs)> chunks, IReadOnlyList<double> measuredMs)
    {
        for (int ci = 0; ci < chunks.Count; ci++)
        {
            var (start, end, estMs) = chunks[ci];
            if (end <= start)
            {
                continue;
            }

            for (int i = start; i < end; i++)
            {
                est[i] = estMs > 0 ? est[i] * measuredMs[ci] / estMs : measuredMs[ci] / (end - start);
            }
        }
    }

    /// <summary>
    /// The chunks <c>[Start, End)</c> of consecutive launches whose estimated times stay within <paramref name="budgetMs"/> (a launch above it
    /// alone), at most <paramref name="maxLaunches"/> launches each, and their estimated times.
    /// </summary>
    internal static List<(int Start, int End, double EstMs)> Chunking(double[] est, double budgetMs, int maxLaunches)
    {
        var chunks = new List<(int Start, int End, double EstMs)>();
        int start = 0;
        double sum = 0;
        for (int i = 0; i <= est.Length; i++)
        {
            bool end = i == est.Length;
            if (end || (i > start && (sum + est[i] > budgetMs || i - start >= maxLaunches)))
            {
                if (i > start)
                {
                    chunks.Add((start, i, sum));
                }

                start = i;
                sum = 0;
            }

            if (!end)
            {
                sum += est[i];
            }
        }

        return chunks;
    }

    /// <summary>Keeps the plan cache bounded like the recordings (<see cref="MaxRecordings"/>, least recently used first out).</summary>
    private void EvictOldestPlan()
    {
        if (_plans.Count < MaxRecordings)
        {
            return;
        }

        var oldest = _plans.MinBy(p => p.Value.LastUse);
        foreach (var c in oldest.Value.Chunks)
        {
            FreeCb(c.Cb);
        }

        _plans.Remove(oldest.Key);
    }

    private Plan BuildPlan(double[] est, Bindings bindings, IReadOnlySet<Value> skipDownloads)
    {
        var launches = _program.Launches;
        var plan = new Plan { Est = est };
        foreach (var (start, end, sum) in Chunking(est, _dev.SubmissionBudgetMs, MaxLaunchesPerCommandBuffer))
        {
            plan.Chunks.Add(new Chunk { Start = start, End = end, EstMs = sum });
        }

        if (plan.Chunks.Count == 0)
        {
            plan.Chunks.Add(new Chunk { Start = 0, End = 0 });
        }

        for (int ci = 0; ci < plan.Chunks.Count; ci++)
        {
            var c = plan.Chunks[ci];
            var cb = AllocCb();
            var bi = new VkCommandBufferBeginInfo();
            _dev.CheckDevice(_dev.Api.vkBeginCommandBuffer(cb, &bi));
            if (ci == 0)
            {
                RecordInputCopies(cb, bindings);
            }
            else
            {
                Barrier(cb, VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderWrite,
                VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderRead | VkAccessFlags.ShaderWrite);
            }

            Record(cb, launches.Skip(c.Start).Take(c.End - c.Start).ToList(), bindings);
            if (ci == plan.Chunks.Count - 1)
            {
                RecordOutputCopies(cb, bindings, skipDownloads);
            }

            _dev.CheckDevice(_dev.Api.vkEndCommandBuffer(cb));
            c.Cb = cb;
        }
        return plan;
    }

    /// <inheritdoc />
    public void ResetState()
    {
        WaitForCompletion();
        RunLaunches(_program.ResetLaunches);
    }

    /// <inheritdoc/>
    public bool CanCopyStateRows => true;

    /// <inheritdoc/>
    public void CopyStateRows(IReadOnlyCollection<string> states, int from, int to, int count)
    {
        _dev.ThrowIfDisposed();
        WaitForCompletion();
        var regions = StateRowCopies.Regions(_program, _borrowedStates, states, from, to, count, b => (long)_alloc[b].Size);
        if (regions.Count == 0)
        {
            return;
        }

        _dev.Immediate(cb =>
        {
            // After the kernels of earlier submissions, before those of later ones.
            Barrier(cb, VkPipelineStageFlags.AllCommands, VkAccessFlags.MemoryWrite, VkPipelineStageFlags.Transfer, VkAccessFlags.TransferRead | VkAccessFlags.TransferWrite);
            foreach (var (b, src, dst, bytes) in regions)
            {
                var a = _alloc[b];
                var region = new VkBufferCopy { srcOffset = a.Offset + (ulong)src, dstOffset = a.Offset + (ulong)dst, size = (ulong)bytes };
                _dev.Api.vkCmdCopyBuffer(cb, a.Buffer, a.Buffer, 1, &region);
            }

            Barrier(cb, VkPipelineStageFlags.Transfer, VkAccessFlags.TransferWrite, VkPipelineStageFlags.AllCommands, VkAccessFlags.MemoryRead | VkAccessFlags.MemoryWrite);
        });
    }

    private void RunLaunches(IReadOnlyList<KernelLaunch> launches)
    {
        if (launches.Count == 0)
        {
            return;
        }

        _dev.Immediate(cb => Record(cb, launches, new Bindings(new Dictionary<string, long>())));
    }

    /// <param name="cb">Command buffer being recorded.</param>
    /// <param name="launches">Launches to record, at most <see cref="MaxLaunchesPerCommandBuffer"/>.</param>
    /// <param name="bindings">Symbol values.</param>
    /// <param name="afterDispatch">Called with -1 before the first launch and with each launch's index in <paramref name="launches"/> after it.</param>
    /// <param name="firstIndex">Program index of the first launch, for <see cref="DiagnosticSwitches.MaxLaunches"/> and launch listings.</param>
    private void Record(VkCommandBuffer cb, IReadOnlyList<KernelLaunch> launches, Bindings bindings,
        Action<int, KernelLaunch, KernelVariant>? afterDispatch = null, int firstIndex = 0)
    {
        if (launches.Count > MaxLaunchesPerCommandBuffer)
        {
            throw new InvalidOperationException($"{launches.Count} launches exceed {MaxLaunchesPerCommandBuffer} per command buffer.");
        }

        afterDispatch?.Invoke(-1, null!, null!);
        var api = _dev.Api;
        byte* pc = stackalloc byte[(int)_dev.PushConstantSize];
        VkPipeline bound = VkPipeline.Null;

        // Profiling serializes every launch (one timestamp delta per kernel) and keeps program order, as does bisecting.
        bool reorder = afterDispatch is null && DiagnosticSwitches.MaxLaunches == int.MaxValue && DiagnosticSwitches.ReorderLaunches;
        int skippedUpTo = 0;
        foreach (var (launch, index, variant, barrierBefore) in HazardTracker.Order(launches, bindings, reorder, _orders, firstIndex))
        {
            if (firstIndex + index >= DiagnosticSwitches.MaxLaunches)
            {
                break;
            }

            // Conditional launches not needed for these bindings (e.g. a fused small-batch kernel at large T).
            for (; afterDispatch is not null && skippedUpTo < index; skippedUpTo++)
            {
                afterDispatch(skippedUpTo, launches[skippedUpTo], null!);
            }

            skippedUpTo = Math.Max(skippedUpTo, index + 1);
            bool hazard = afterDispatch is not null // profiling: serialize so each timestamp delta is one kernel
                       || barrierBefore;
            if (hazard && !DiagnosticSwitches.NoBarriers)
            {
                Barrier(cb, VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderWrite,
                    VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderRead | VkAccessFlags.ShaderWrite);
            }

            var pipe = _dev.Pipeline(variant.Kernel);
            if (pipe != bound)
            {
                api.vkCmdBindPipeline(cb, VkPipelineBindPoint.Compute, pipe);
                bound = pipe;
            }

            int off = 0;
            foreach (var arg in launch.Args.Where(a => a is PointerArg))
            {
                var p = (PointerArg)arg;
                *(ulong*)(pc + off) = _alloc[p.Buffer].Address + (ulong)p.ByteOffset;
                off += 8;
            }
            foreach (var arg in launch.Args.Where(a => a is not PointerArg))
            {
                switch (arg)
                {
                    case UIntArg u: *(uint*)(pc + off) = u.Value; break;
                    case FloatArg f: *(float*)(pc + off) = f.Value; break;
                    case SymbolArg s: *(uint*)(pc + off) = (uint)(bindings[s.Symbol] * s.Multiplier); break;
                }
                off += 4;
            }
            if (off > _dev.PushConstantSize)
            {
                throw new InvalidOperationException($"{launch.Name}: {off} bytes of arguments exceed push constant space.");
            }

            api.vkCmdPushConstants(cb, _dev.PipelineLayout, VkShaderStageFlags.Compute, 0, (uint)((off + 3) & ~3), pc);
            var g = variant.Grid(bindings);
            if (DiagnosticSwitches.ListLaunches)
            {
                Console.Error.WriteLine($"[launch {firstIndex + index}]{(hazard ? " (barrier)" : "")} {launch.Name} {variant.Kernel.CacheKey} grid {g.X}x{g.Y}x{g.Z}");
            }

            api.vkCmdDispatch(cb, g.X, g.Y, g.Z);
            afterDispatch?.Invoke(index, launch, variant);
        }

        for (; afterDispatch is not null && skippedUpTo < launches.Count && firstIndex + skippedUpTo < DiagnosticSwitches.MaxLaunches; skippedUpTo++)
        {
            afterDispatch(skippedUpTo, launches[skippedUpTo], null!);
        }
        // Make results visible to the host.
        Barrier(cb, VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderWrite, VkPipelineStageFlags.Host, VkAccessFlags.HostRead);
    }

    private void Copy(VkCommandBuffer cb, Allocation src, Allocation dst, ulong offset, ulong size)
    {
        if (size == 0)
        {
            return;
        }

        var region = new VkBufferCopy { srcOffset = src.Offset + offset, dstOffset = dst.Offset + offset, size = Math.Min(size, Math.Min(src.Size, dst.Size) - offset) };
        _dev.Api.vkCmdCopyBuffer(cb, src.Buffer, dst.Buffer, 1, &region);
    }

    private void RecordInputCopies(VkCommandBuffer cb, Bindings b)
    {
        Copy(cb, _staging[_program.RuntimeBuffer], _alloc[_program.RuntimeBuffer], 0, 256);
        if (_forwarded.Count > 0)
        {
            // The producers' kernels wrote the forwarded values in earlier submissions; those in the shared memory are read where they are.
            Barrier(cb, VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderWrite, VkPipelineStageFlags.Transfer | VkPipelineStageFlags.ComputeShader,
                VkAccessFlags.TransferRead | VkAccessFlags.ShaderRead);
        }

        foreach (var r in _program.InputRefs.Values)
        {
            if (_forwarded.TryGetValue(r.Buffer, out var f))
            {
                ulong size = (ulong)r.UsedBytes(b);
                var dst = _alloc[r.Buffer];
                var region = new VkBufferCopy { srcOffset = f.Source.Offset + (ulong)(r.ByteOffset + f.SourceOffset), dstOffset = dst.Offset + (ulong)r.ByteOffset, size = size };
                if (size > 0 && (f.Source.Buffer != dst.Buffer || region.srcOffset != region.dstOffset))
                {
                    _dev.Api.vkCmdCopyBuffer(cb, f.Source.Buffer, dst.Buffer, 1, &region);
                }

                continue;
            }

            Copy(cb, Staging(r.Buffer), _alloc[r.Buffer], (ulong)r.ByteOffset, (ulong)r.UsedBytes(b));
        }

        Barrier(cb, VkPipelineStageFlags.Transfer, VkAccessFlags.TransferWrite,
            VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderRead | VkAccessFlags.ShaderWrite);
    }

    /// <summary>Output bytes from which a recording downloads its outputs on the transfer queue (<see cref="VulkanDevice.TransferFamily"/>).</summary>
    private const ulong TransferQueueMinBytes = 1 << 20;

    /// <summary>The outputs as a skip set: the compute command buffers of a recording that downloads on the transfer queue copy none.</summary>
    private HashSet<Value> AllOutputs => field ??= [.. _program.OutputRefs.Keys];

    /// <summary>
    /// True when a recording downloads its outputs on the transfer queue: the device has one and the outputs total at least
    /// <see cref="TransferQueueMinBytes"/> (below that, the second submission costs more than the slower copy). Data-dependent
    /// counts are read back with the outputs.
    /// </summary>
    private bool UsesTransferQueue(Bindings b, IReadOnlySet<Value> skipDownloads)
    {
        if (_dev.TransferFamily < 0)
        {
            return false;
        }

        ulong bytes = 0;
        foreach (var (value, r) in _program.OutputRefs)
        {
            bytes += skipDownloads.Contains(value) ? 0 : (ulong)r.UsedBytes(b);
        }

        return bytes >= TransferQueueMinBytes;
    }

    /// <summary>
    /// The transfer-queue command buffer that copies the outputs (except <paramref name="skipDownloads"/>) and the data-dependent
    /// counts to their host staging buffers, after the compute submission has signalled <see cref="_computeDone"/>.
    /// </summary>
    private VkCommandBuffer RecordDownload(Bindings b, IReadOnlySet<Value> skipDownloads)
    {
        var ai = new VkCommandBufferAllocateInfo { commandPool = _transferPool, level = VkCommandBufferLevel.Primary, commandBufferCount = 1 };
        VkCommandBuffer cb;
        _dev.CheckDevice(_dev.Api.vkAllocateCommandBuffers(&ai, &cb));
        var beginInfo = new VkCommandBufferBeginInfo();
        _dev.CheckDevice(_dev.Api.vkBeginCommandBuffer(cb, &beginInfo));
        foreach (var (value, r) in _program.OutputRefs)
        {
            if (!skipDownloads.Contains(value))
            {
                Copy(cb, _alloc[r.Buffer], Staging(r.Buffer), (ulong)r.ByteOffset, (ulong)r.UsedBytes(b));
            }
        }

        foreach (var slot in _program.ProducedSymbols.Values)
        {
            Copy(cb, _alloc[slot.Buffer], _staging[slot.Buffer], (ulong)slot.ByteOffset, sizeof(int));
        }

        Barrier(cb, VkPipelineStageFlags.Transfer, VkAccessFlags.TransferWrite, VkPipelineStageFlags.Host, VkAccessFlags.HostRead);
        _dev.CheckDevice(_dev.Api.vkEndCommandBuffer(cb));
        return cb;
    }

    private void RecordOutputCopies(VkCommandBuffer cb, Bindings b, IReadOnlySet<Value> skipDownloads)
    {
        Barrier(cb, VkPipelineStageFlags.ComputeShader, VkAccessFlags.ShaderWrite, VkPipelineStageFlags.Transfer, VkAccessFlags.TransferRead);
        foreach (var (value, r) in _program.OutputRefs)
        {
            if (skipDownloads.Contains(value))
            {
                continue;
            }

            Copy(cb, _alloc[r.Buffer], Staging(r.Buffer), (ulong)r.ByteOffset, (ulong)r.UsedBytes(b));
        }

        foreach (var slot in _program.ProducedSymbols.Values)
        {
            Copy(cb, _alloc[slot.Buffer], _staging[slot.Buffer], (ulong)slot.ByteOffset, sizeof(int));
        }

        Barrier(cb, VkPipelineStageFlags.Transfer, VkAccessFlags.TransferWrite, VkPipelineStageFlags.Host, VkAccessFlags.HostRead);
    }

    private void Barrier(VkCommandBuffer cb, VkPipelineStageFlags src, VkAccessFlags srcAccess, VkPipelineStageFlags dst, VkAccessFlags dstAccess)
    {
        var mb = new VkMemoryBarrier { srcAccessMask = srcAccess, dstAccessMask = dstAccess };
        _dev.Api.vkCmdPipelineBarrier(cb, src, dst, 0, 1, &mb, 0, null, 0, null);
    }

    /// <summary>Number of dispatches and barriers in the command buffer for the given token count.</summary>
    public (int Dispatches, int Barriers) Stats(long tokens)
    {
        var s = Schedule(tokens);
        return (s.Count, s.Count(x => x.BarrierBefore));
    }

    /// <summary>Launch order with the barriers <see cref="Execute(RunParameters)"/> places (for diagnostics).</summary>
    public IReadOnlyList<(string Name, bool BarrierBefore)> Schedule(long tokens = 1)
    {
        var bindings = new Bindings(_program.Symbols.ToDictionary(s => s, _ => tokens));
        return [.. HazardTracker.Order(_program.Launches, bindings, DiagnosticSwitches.ReorderLaunches).Select(o => (o.Launch.Name, o.BarrierBefore))];
    }

    /// <inheritdoc />
    public void Dispose()
    {
        // Claimed before waiting for the device: a second (concurrent) call must not free the buffers and host registrations again.
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }

        if (!_dev.IsDisposed)
        {
            WaitForCompletion();
            ReleaseInputCopy();
        }

        if (_inputStatistics is not null)
        {
            try
            {
                if (!_dev.IsDisposed)
                {
                    FlushInputStatisticsNow();
                }
            }
            catch (InvalidOperationException)
            {
                // The sums since the last flush are lost with the failed execution.
            }
            finally
            {
                _inputStatistics.Dispose();
            }
        }

        try
        {
            if (_dev.PendingShared == this)
            {
                _dev.PendingShared = null;
            }

            // A copy BeginStreaming started without an execution may still write the shared weight buffers.
            _streaming?.Wait();
        }
        catch (AggregateException)
        {
            // Its failure belongs to the execution that never came.
        }

        if (_dev.IsDisposed)
        {
            // The device was disposed first (out of order): destroying it released this segment's command buffers, pools, fences
            // and memory, and calling into the destroyed VkDevice would crash. Only the shared-weight holds are given back.
            foreach (var lease in _leases.Values)
            {
                lease.Dispose();
            }

            _leases.Clear();
            _alloc.Clear();
            _staging.Clear();
            return;
        }

        foreach (nint source in _imports)
        {
            _dev.HostImports!.Release((byte*)source);
        }

        _imports.Clear();
        // Every Execute waits for its fence, so no work of this segment is in flight; no device-wide wait (it would
        // stall, and need the queue lock against, the other models sharing the device).
        foreach (var cbs in _recorded.Values)
        {
            FreeCbs(cbs);
        }

        _recorded.Clear();
        FreeDownloads();
        foreach (var p in _plans.Values)
        {
            foreach (var c in p.Chunks)
            {
                FreeCb(c.Cb);
            }
        }

        _plans.Clear();
        foreach (var (b, a) in _alloc)
        {
            if (_sharedArenas.TryGetValue(b, out var arena))
            {
                arena.Release();
            }
            else if (!_leases.ContainsKey(b) && !_borrowedStates.Contains(b))
            {
                _dev.Memory.Free(a);
            }
        }

        foreach (var lease in _leases.Values)
        {
            lease.Dispose();
        }

        _leases.Clear();
        _alloc.Clear();
        foreach (var (b, a) in _staging)
        {
            if (_sharedStaging.TryGetValue(b, out var shared))
            {
                shared.Release();
            }
            else
            {
                _dev.Memory.Free(a);
            }
        }

        _staging.Clear();
        _dev.Api.vkDestroyFence(_fence, null);
        if (_inputCopyFence != VkFence.Null)
        {
            _dev.Api.vkDestroyFence(_inputCopyFence, null);
        }

        _dev.Api.vkDestroyQueryPool(_stepPool, null);
        _dev.Api.vkDestroyCommandPool(_pool, null);
        if (_transferPool != VkCommandPool.Null)
        {
            _dev.Api.vkDestroyCommandPool(_transferPool, null);
            _dev.Api.vkDestroySemaphore(_computeDone, null);
        }
    }
}
