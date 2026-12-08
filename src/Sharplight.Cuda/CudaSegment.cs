using System.Diagnostics;
using Sharplight.Cuda.Interop;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Shaders.Lowering;

namespace Sharplight.Cuda;

/// <summary>
/// A compiled segment on a CUDA device: owns the device buffers of its <see cref="KernelProgram"/> and launches its kernels on a stream of
/// its own, from a recording per distinct binding of the symbolic dimensions (kernels, arguments and grids resolved once). Launches on one
/// stream run in order, so no barriers are needed; a captured step graph runs the launches of each hazard batch (the Vulkan recorder's
/// barrier placement) side by side on side streams (<see cref="CudaConcurrentLanes"/>). Small inputs and outputs are copied asynchronously on the stream through page-locked staging (<see cref="CudaHostStaging"/>), larger ones synchronously. An execution returns once its work is
/// submitted (the host can prepare the next step meanwhile); the segment waits for it before it reads an output, takes an input, copies
/// state or runs again, and before another segment of its compiled model on the device runs (<see cref="CudaDevice.PendingOf"/>; segments
/// of other models share no buffers with it and run concurrently). Profiled executions wait at once.
/// </summary>
internal sealed unsafe class CudaSegment : IStreamedSegment, Runtime.Experts.IDiskExpertBankSegment, IPartialOutputSegment, IDeviceForwardingSegment, IDeviceInputCopySegment, IProfiledSegment
{
    /// <summary>
    /// Most steps kept recorded per segment (one per distinct symbol binding): the decode steps of every batch size of a 64-slot
    /// decoder and its prompt-bearing step shapes (each graph also counts against the device's memory, see <see cref="RunStep"/>).
    /// </summary>
    private const int MaxRecordings = 128;

    /// <summary>Runtime scalar slots (uints) of the runtime buffer.</summary>
    private const int RuntimeSlots = 64;

    private readonly CudaDevice _dev;
    private readonly KernelProgram _program;
    private readonly CompileOptions _options;
    private readonly Dictionary<BufferDecl, CudaBuffer> _alloc = [];
    /// <summary>Weight buffers held through <see cref="CompileOptions.SharedWeights"/> (their buffers are freed by the lease).</summary>
    private readonly Dictionary<BufferDecl, SharedWeightLease<CudaBuffer>> _leases = [];
    /// <summary>State buffers another segment of the same graph allocated (and frees).</summary>
    private readonly HashSet<BufferDecl> _borrowedStates = [];
    /// <summary>Activation buffers shared with the model's other segments on this device (see <see cref="SharedArena{T}"/>).</summary>
    private readonly Dictionary<BufferDecl, SharedArenaBuffer<CudaBuffer>> _sharedArenas = [];
    /// <summary>
    /// The cuBLASLt workspace of the library GEMMs (<see cref="CudaBlas"/>), shared with the other segments of this segment's sharing scope on
    /// the device (they run one at a time); null while the segment has no library launch (#607).
    /// </summary>
    private SharedArenaBuffer<CudaBuffer>? _blasWorkspace;
    /// <summary>With <see cref="CompileOptions.StreamWeights"/>: the weight buffers, copied in at every execution (see <see cref="StreamWeights"/>).</summary>
    private readonly List<BufferDecl> _streamedWeights = [];
    private IReadOnlyDictionary<BufferDecl, (int Rank, long Bytes)>? _streamRanks;
    /// <summary>
    /// Streamed weights read from page-locked mapped memory: the buffer and the registered (page-aligned) host range it reads from — its own
    /// mapped source, or for a piece of rows of every expert of a split bank (#768) the mapped bank it was cut from, registered once for all
    /// its pieces (<see cref="WeightSourceMemory.TryGetHostRange"/>; the device counts the holders).
    /// </summary>
    private readonly List<(BufferDecl Buffer, nint Start, long Bytes)> _registeredWeights = [];
    /// <summary>
    /// The device's staged copier when an expert bank of this sparse segment could not be page-locked and staged expert copies are on
    /// (<see cref="CudaDevice.StagedExpertCopies"/>; its <see cref="_registeredWeights"/> entry is empty): the bank's copies go through it
    /// instead of taking the calling thread (#1427).
    /// </summary>
    private CudaStagedCopier? _copier;
    /// <summary>
    /// The device's host-gather kernel when an expert bank of this sparse segment could not be page-locked on a device that reads pageable
    /// memory (<see cref="CudaDevice.HmmExpertCopies"/>; its <see cref="_registeredWeights"/> entry is empty): the bank's copies are reads of
    /// the mapping by the GPU (#1432). Takes precedence over <see cref="_copier"/>.
    /// </summary>
    private CudaHostGather? _gather;
    /// <summary>
    /// With <see cref="CompileOptions.SparseExpertSlots"/>: the expert-indexed weight banks, each holding that many experts (shared with the
    /// model's other sparse segments on the device), the host address of each expert's bytes (<see cref="WeightSourceMemory.PartPointer"/>:
    /// a contiguous mapped bank or a stack of per-expert row slices) and the bytes of one expert.
    /// </summary>
    private readonly List<(BufferDecl Buffer, nint[] Parts, long ExpertBytes)> _sparseWeights = [];
    /// <summary>The host address of each expert of the streamed expert banks of <see cref="_streamedBanks"/> (<see cref="WeightSourceMemory.PartPointer"/>).</summary>
    private readonly Dictionary<BufferDecl, nint[]> _bankParts = [];
    /// <summary>
    /// Per whole expert bank of a streamed compilation whose experts are on disk (<see cref="IComputeDevice.StreamsFromExpertCache"/>): the weight
    /// in the expert cache. <see cref="CopyDiskExperts"/> fills the bank's selected experts from the cache's slots, a chunk at a time.
    /// </summary>
    private readonly List<Runtime.Experts.StreamedDiskBank<BufferDecl>> _streamedDisk = [];
    /// <summary>Recorded on the upload stream after a chunk's copies from the expert cache's slots (<see cref="CopyDiskExperts"/>).</summary>
    private nint _diskCopyDone;
    /// <summary>
    /// With <see cref="CompileOptions.SparseExpertSlots"/>: the expert ids input (rewritten to slots), the experts of the bank and the
    /// per-expert tables the segment gathers rows of by those ids (e.g. the experts' biases).
    /// </summary>
    private readonly SparseExpertLayout? _sparse;
    /// <summary>The experts the last <see cref="SetInput"/> of the ids selected, in slot order (their weights are copied in at the next execution).</summary>
    private readonly SparseExpertSelection? _sparseSelection;
    /// <summary>The copies of the selected experts of an execution (destination, source, bytes, from page-locked memory), reused.</summary>
    private readonly List<(ulong Destination, ulong Source, nuint Bytes, bool Locked)> _sparseCopies = [];
    /// <summary>Most copies in one batched call.</summary>
    private const int MaxBatchedCopies = 256;
    /// <summary>
    /// The mapped expert banks of the streamed weights in their stored layout (page-locked or copied through staging) and their experts: <see cref="BeginStreaming(ReadOnlySpan{int})"/>
    /// copies only the experts a pass selects of them.
    /// </summary>
    private readonly Dictionary<BufferDecl, int> _streamedBanks = [];
    /// <summary>Per expert of the bank being copied, whether the pass selects it (reused).</summary>
    private bool[] _usedExperts = [];
    /// <summary>Recorded on the upload stream after the streamed weights' copies (<see cref="BeginStreaming()"/>).</summary>
    private nint _streamDone;
    /// <summary>Input and output buffers allocated so far by a streamed or sparse compilation (their ordinals key the shared buffers).</summary>
    private int _streamedInputs;
    private int _streamedOutputs;
    private bool _streaming;
    /// <summary>Inputs copied from an earlier segment's output buffer instead of from <see cref="SetInput"/> (<see cref="TryForwardFrom"/>).</summary>
    private readonly Dictionary<BufferDecl, (CudaBuffer Source, long SourceOffset)> _forwarded = [];
    /// <summary>The input and output buffers that live in the memory of <see cref="CompileOptions.SegmentIo"/>, with their offsets there.</summary>
    private readonly IReadOnlyDictionary<BufferDecl, (long Offset, bool HostInput)> _segmentIo;
    private readonly Dictionary<string, CudaRecordedLaunch[]> _recorded = [];

    /// <summary>Per recording key: the choice among the program's arena placements (<see cref="PlacementTrial"/>; only with alternatives).</summary>
    private readonly Dictionary<string, PlacementTrial> _placementTrials = [];

    /// <summary>The trial and placement of the pending execution when it is a measured replay, else null.</summary>
    private (PlacementTrial Trial, int Placement)? _pendingPlacement;

    /// <summary>Executions of each recording so far, and its instantiated CUDA graph once it has repeated (see <see cref="RunStep"/>).</summary>
    private readonly Dictionary<string, (int Runs, nint Graph, nint Exec)> _graphs = [];
    /// <summary>The driver memory counted for each instantiated graph of <see cref="_graphs"/> (<see cref="CudaDevice.TryChargeDriverMemory"/>).</summary>
    private readonly Dictionary<string, long> _graphBytes = [];
    /// <summary>Steps whose graph did not fit the device (or the driver refused): they run launch by launch.</summary>
    private readonly HashSet<string> _uncaptured = [];

    /// <summary>
    /// True when the stream's previous launch was a kernel whose grid the GPU holds at once (one wave). A kernel is launched as the
    /// programmatic dependent of the previous one only when both fit in one wave: a dependent's waiting blocks take SM slots that a
    /// kernel with further waves would need, and a multi-wave dependent's early blocks are placed while the previous kernel still
    /// holds the SMs (RTX PRO 4500 decode steps at 1 / 16 / 64 sequences, mean of two runs, benchmarks.md §58.3: every kernel early:
    /// Qwen3-8B-FP8 -0.3 / +1.5 / +1.9 %, gpt-oss-20b -1.5 / -1.2 / -0.9 %; after one-wave kernels: -0.2 / -1.0 / +0.9 % and
    /// -1.1 / +0.1 / 0 %; both one wave: -0.2 / -0.4 / -0.2 % and -0.7 / +0.2 / +0.1 %).
    /// The exception (#1973) is a multi-wave kernel with an independent prologue (<see cref="CudaKernel.HasIndependentPrologue"/>) after a
    /// one-wave kernel: the FP8 gate / up GEMM (tail-split, 428 blocks at 64 rows) after the one-row norm starts its weight loads early,
    /// Qwen3-8B-FP8 decode at 64 x 1,792 0.06 ms per step faster on the RTX 5090, the other cells unchanged (benchmarks/1973.md). Measured
    /// there without gain and so not done: a one-wave kernel after a multi-wave one (the quantize after the decode attention, the split-KV
    /// combine: -0.03 ms at 64 rows, +0.04 ms for Qwen3-8B-AWQ at 16 x 4,096) and the decode attention as a dependent of <c>rope_qkv</c>
    /// (+0.1-0.2 ms, also with a shared-memory carveout for <c>rope_qkv</c>). <c>SHARPLIGHT_CUDA_PDL_WAVES=0</c> turns the exception off.
    /// </summary>
    private bool _previousOneWave;

    /// <summary>
    /// Shared memory per multiprocessor of the stream's previous kernel launch at its occupancy (<see cref="CudaKernel.SharedPerBlock"/>
    /// times <see cref="CudaKernel.BlocksPerMultiprocessor"/>): the shared share of the L1 / shared split its blocks run with. A kernel is
    /// launched as its programmatic dependent only when the blocks it places on one multiprocessor (one wave spread over all of them)
    /// fit that share: the dependent's blocks are placed while the previous kernel's last blocks run, and a multiprocessor whose split
    /// has no room for them cannot take them, so they pile up on the few idle multiprocessors (RTX PRO 4500, bench/s99_pdl_placement.cu:
    /// 32 blocks of 4.2 KB after 108 blocks without shared memory land 6 per multiprocessor on 3-4 of them and take 6x as long; after
    /// 108 blocks of 1 KB they spread one per multiprocessor; benchmarks.md section 99.1). A dependent is also launched early when the
    /// two grids fit the multiprocessors at one block each (<see cref="_previousBlocks"/>: its blocks find idle multiprocessors; counted
    /// at the dependent's full occupancy instead, bert-base b1 gives back 3 %), and so is a kernel with an independent prologue
    /// (<see cref="CudaKernel.HasIndependentPrologue"/>: the FP8 GEMMs' weight loads before their wait), whose overlap outweighs the
    /// placement (Qwen3-8B-FP8 decode at 16 sequences 0.5 % faster).
    /// </summary>
    private long _previousShared;

    /// <summary>
    /// Shared memory per multiprocessor (driver reservation included) a dependent's blocks always find next to a running kernel, even one
    /// without shared memory: twice the driver's reservation per block (<c>SHARPLIGHT_CUDA_PDL_SHARED_FLOOR</c> overrides it). RTX PRO 4500,
    /// bench/s99_pdl_placement.cu, 16 blocks after 108 / 180 / 328 blocks without shared memory: up to 1.5 KB of dynamic shared memory
    /// per block (2.5 KB with the reservation) they spread one per multiprocessor, from 2 KB (3 KB) they pile up (benchmarks.md
    /// section 100.3). It admits the one-row norms (1 KB of reduction scratch) after full-GPU reductions.
    /// </summary>
    private long DependentSharedFloor => DiagnosticSwitches.DependentSharedFloor ?? 2L * _dev.Properties.ReservedSharedMemoryPerBlock;

    /// <summary>Blocks of the stream's previous kernel launch (see <see cref="_previousShared"/>).</summary>
    private long _previousBlocks;
    /// <summary>When each recording last ran (a counter of executions): the least recently run one is evicted first.</summary>
    private readonly Dictionary<string, long> _lastExecuted = [];
    private long _executions;
    private readonly nint _stream;
    /// <summary>Whether the stream's driver memory is counted as the device's (<see cref="CudaDevice.ChargeDriverMemory"/>).</summary>
    private readonly bool _streamCharged;

    /// <summary>Barrier placement of each recorded launch set (see <see cref="HazardTracker.Order(IReadOnlyList{KernelLaunch}, Bindings, bool, Dictionary{string, ValueTuple{int, bool}[]}, int)"/>).</summary>
    private readonly Dictionary<string, (int Index, bool BarrierBefore)[]> _orders = [];
    private readonly nint _start;
    private readonly nint _end;
    /// <summary>Pinned host copy of the runtime scalar slots, uploaded at the start of every execution.</summary>
    private readonly uint* _runtimeSlots;
    /// <summary>Whether <see cref="_runtimeSlots"/> is page-locked (see <see cref="CudaDevice.AllocateHost"/>).</summary>
    private readonly bool _runtimeSlotsPinned;
    /// <summary>Page-locked copies of the small inputs and outputs (asynchronous copies on the segment's stream).</summary>
    private readonly CudaHostStaging _staging;
    /// <summary>Inputs uploaded from <see cref="_staging"/> since the last execution (a second upload of one waits for the first).</summary>
    private readonly HashSet<Value> _stagedInputs = [];
    /// <summary>Outputs the last execution downloads into <see cref="_staging"/>, with their byte counts.</summary>
    private readonly Dictionary<Value, long> _stagedOutputs = [];
    private static readonly HashSet<Value> s_noSkips = [];
    /// <summary>The pending segment of this segment's sharing scope (<see cref="CudaDevice.PendingOf"/>).</summary>
    private readonly System.Runtime.CompilerServices.StrongBox<CudaSegment?> _scopePending;
    private int _disposed;

    internal CudaSegment(CudaDevice dev, GraphSegment segment, KernelProgram program, CompileOptions options)
    {
        _dev = dev;
        _program = program;
        _options = options;
        _scopePending = dev.PendingOf(options.StateScope);
        _segmentIo = SegmentIoBuffers.Of(program, segment, options);
        Segment = segment;
        try
        {
            dev.Enter();
            dev.ChargeDriverMemory(CudaDevice.StreamBytes, $"the stream of segment {segment.Index}");
            _streamCharged = true;
            int created = dev.CreateStream(out nint stream);
            if (created != 0)
            {
                throw created == CudaApi.ErrorOutOfMemory
                    ? dev.OutOfMemory(CudaDevice.StreamBytes, $"the stream of segment {segment.Index}", "cuStreamCreate: out of memory.")
                    : CudaApi.Failure(created, $"CUDA cuStreamCreate failed: {CudaApi.ErrorText(created)}", dev);
            }

            _stream = stream;
            nint start;
            nint end;
            CudaApi.Check(CudaApi.cuEventCreate(&start, CudaApi.EventDefault), "cuEventCreate");
            _start = start;
            CudaApi.Check(CudaApi.cuEventCreate(&end, CudaApi.EventDefault), "cuEventCreate");
            _end = end;
            _runtimeSlots = (uint*)dev.AllocateHost(RuntimeSlots * sizeof(uint), out _runtimeSlotsPinned);
            _staging = new CudaHostStaging(dev);
            new Span<uint>(_runtimeSlots, RuntimeSlots).Clear();

            if (options.StreamWeights && options.SparseExpertSlots > 0)
            {
                _sparse = SparseExpertLayout.Of(segment);
                _sparseSelection = new SparseExpertSelection(_sparse.Experts, options.SparseExpertSlots);
            }

            long bytes = 0;
            foreach (var b in program.Buffers)
            {
                bytes += AllocateBuffer(b);
            }

            if (HasLibraryLaunches(program))
            {
                bytes += AcquireBlasWorkspace();
            }

            DeviceMemoryBytes = bytes;
            var uploadTimer = Stopwatch.StartNew();
            if (_sparse is not null)
            {
                PrepareSparseWeights();
            }
            else if (_streamedWeights.Count == 0)
            {
                UploadWeights();
            }
            else
            {
                RegisterStreamedSources();
            }
            if (DiagnosticSwitches.TimingLog(options) is { } timingLog)
            {
                timingLog($"[load] upload segment {segment.Index}: {uploadTimer.ElapsedMilliseconds} ms, {program.Buffers.Where(b => b.Kind == BufferKind.Weight).Sum(b => b.Bytes) / 1e9:F2} GB; "
                    + string.Join(", ", program.Buffers.Where(b => b.Kind != BufferKind.Weight).GroupBy(b => b.Kind).Select(g => $"{g.Key} {g.Sum(b => b.Bytes) / 1048576.0:F1} MiB")));
            }

            // Buffers are zeroed and weights copied on the device's upload stream; the segment's stream must see them.
            dev.Synchronize();
            KernelLaunch.WaitForKernels(program.ResetLaunches, options.CancellationToken);
            RunLaunches(program.ResetLaunches);
            _inputStatistics = InputStatisticsReadback.Register(program, FlushInputStatistics);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>The registration of the segment's input statistics with their collector (<see cref="KernelProgram.InputStatistics"/>), or null.</summary>
    private IDisposable? _inputStatistics;

    /// <summary>Adds the device sums of the input statistics to their entries and zeroes them (<see cref="Runtime.MatMulInputStatistics.Flush"/>).</summary>
    private void FlushInputStatistics()
    {
        if (Volatile.Read(ref _disposed) != 0)
        {
            return;
        }

        FlushInputStatisticsNow();
    }

    private void FlushInputStatisticsNow()
    {
        WaitForCompletion();
        _dev.Enter();
        InputStatisticsReadback.AddTo(_program, (b, bytes) =>
        {
            fixed (byte* target = bytes)
            {
                CudaApi.Check(CudaApi.cuMemcpyDtoHAsync(target, _alloc[b].Pointer, (nuint)bytes.Length, _stream), "cuMemcpyDtoHAsync");
                Synchronize("the download of input statistics " + b.Name);
            }
        }, buffers =>
        {
            foreach (var b in buffers)
            {
                CudaApi.Check(CudaApi.cuMemsetD8Async(_alloc[b].Pointer, 0, (nuint)b.Bytes, _stream), "cuMemsetD8Async");
            }

            Synchronize("the reset of the input statistics of segment " + Segment.Index);
        });
    }

    /// <inheritdoc />
    public GraphSegment Segment { get; }

    /// <inheritdoc />
    public long DeviceMemoryBytes { get; }

    /// <summary>GPU time (first to last launch) of the most recent <see cref="Execute(RunParameters)"/>, in ms (waits for it).</summary>
    public double LastGpuMs
    {
        get
        {
            WaitForExecution();
            return _lastGpuMs;
        }
        private set => _lastGpuMs = value;
    }

    /// <inheritdoc />
    /// <remarks>Waits for the execution.</remarks>
    public SegmentRunTimings LastRunTimings
    {
        get
        {
            WaitForExecution();
            return _lastRunTimings;
        }
    }

    private double _lastGpuMs;
    /// <summary>When the pending execution was submitted (<see cref="SleepWhileRunning"/>).</summary>
    private long _submitted;
    /// <summary>How long before an execution's predicted end <see cref="SleepWhileRunning"/> stops sleeping (ms).</summary>
    private const double SleepWaitMarginMs = 2;
    /// <summary>Executions predicted shorter than this (ms) are waited for by spinning alone (<see cref="SleepWhileRunning"/>).</summary>
    private const double SleepWaitMinMs = 4;
    private SegmentRunTimings _lastRunTimings;
    private readonly object _completion = new();
    /// <summary>What the submitted, not yet waited for execution ran (for error messages); null when none is in flight.</summary>
    private string? _pending;
    /// <summary>Whether the pending execution's GPU time comes from the <see cref="_start"/> / <see cref="_end"/> events.</summary>
    private bool _pendingTimed;
    private SegmentRunTimings _pendingTimings;
    private bool _replayed;

    /// <inheritdoc />
    public bool RecordsShapes => true;

    /// <inheritdoc />
    /// <remarks>True unless every execution is profiled (<see cref="Profile"/>) or synchronized per launch.</remarks>
    public bool ExecutesAsynchronously => !Profile && !DiagnosticSwitches.SyncEachLaunch && _program.ProducedSymbols.Count == 0;

    /// <summary>Per-launch GPU timing (launches back to back between timer stamps, #1721). Defaults to on with <c>SHARPLIGHT_CUDA_PROFILE=1</c>.</summary>
    public bool Profile { get; set; } = DiagnosticSwitches.Profile;

    /// <summary>Accumulated GPU time per launch name (key: "&lt;launch&gt; T=&lt;tokens&gt;").</summary>
    public Dictionary<string, (double Ms, int Count, double MinMs)> ProfileData { get; } = [];

    /// <inheritdoc />
    IReadOnlyDictionary<string, (double Ms, int Count, double MinMs)> IProfiledSegment.ProfileData => ProfileData;

    /// <summary>Clears <see cref="ProfileData"/>.</summary>
    public void ResetProfile() => ProfileData.Clear();

    /// <summary>The full labels of the program's launches, in program order (tests count launches the profile keys merge).</summary>
    internal IEnumerable<string> LaunchLabels => _program.Launches.Select(l => l.Name);

    /// <summary>The buffers of the segment's program (tests: the layouts the lowering chose for its weights).</summary>
    internal IReadOnlyList<BufferDecl> Buffers => _program.Buffers;

    /// <summary>The kernel variants each launch chooses from, by label, in program order (tests check which forms were planned).</summary>
    internal IEnumerable<(string Label, int Variants)> LaunchVariantCounts => _program.Launches.Select(l => (l.Name, l.Variants.Count));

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

    /// <summary>What a buffer holds, for out-of-memory messages.</summary>
    private static string Purpose(BufferDecl buffer) => $"{buffer.Kind.ToString().ToLowerInvariant()} buffer {buffer.Name}";

    /// <summary>Allocates (or borrows) the buffer of <paramref name="b"/>; returns the bytes this segment newly holds.</summary>
    private long AllocateBuffer(BufferDecl b)
    {
        if (b.Kind == BufferKind.Weight && _sparse is { } sparse && _options.StateScope is { } sparseScope)
        {
            return AllocateSparseWeight(b, sparse.Experts, sparse.Tables, sparseScope);
        }

        // Streamed weights: the streamed segments of one graph on this device share the memory, by the weights' rank in size.
        if (b.Kind == BufferKind.Weight && _options.StreamWeights && _options.StateScope is { } streamScope)
        {
            var (rank, streamBytes) = (_streamRanks ??= StreamedWeightRanks.Of(_program, _options))[b];
            if (b.Weight is { } weight && b.Repack == WeightRepack.None && b.InitialData is null && _options.DiskExperts?.Find(weight) is { } disk
                && b.Bytes == weight.ByteSize && b.Bytes % disk.Experts == 0)
            {
                // Filled from the expert cache's slots, never from the file's mapping.
                _streamedDisk.Add(new Runtime.Experts.StreamedDiskBank<BufferDecl>(b, disk));
            }

            _streamedWeights.Add(b);
            return ShareArena(streamScope, $"stream{_options.StreamBuffer}:{rank}", b, streamBytes);
        }

        if (b.Kind == BufferKind.Weight && b.Weight is { } w && _options.SharedWeights is { } shared)
        {
            // Weights shared with the other compiled models of this source on the device (e.g. a draft head's LM head).
            var lease = shared.Acquire(_dev, WeightBufferKey.For(w, LayoutName(b)), b.Bytes, () => _dev.Allocate(b.Bytes, Purpose(b)), _dev.Free);
            _leases[b] = lease;
            _alloc[b] = lease.Buffer;
            return lease.MustFill ? b.Bytes : 0;
        }

        // The segments of one graph on this device run one after another and share their transient buffers.
        if (b.Kind == BufferKind.Activations && _options.StateScope is { } arenaScope)
        {
            return ShareArena(arenaScope, b.Name, b);
        }

        // The values that cross the graph's segments on this device share memory by their live ranges (a value one segment leaves to a later
        // one has one place for both).
        if (_segmentIo.TryGetValue(b, out var io))
        {
            long added = ShareArena(_options.StateScope!, $"segment-io{_options.SegmentIo!.DeviceSlot}", b, _options.SegmentIo.Bytes);
            _alloc[b] = new CudaBuffer(_alloc[b].Pointer + (ulong)io.Offset, b.Bytes, owned: false);
            return added;
        }

        // The streamed and sparse compilations of a graph's CPU expert segments run one at a time, each from its inputs set by the host to
        // its outputs read back (no device forwarding reaches them): they share their input and output buffers too.
        if (b.Kind is BufferKind.Input or BufferKind.Output && _options.StreamWeights && _options.StateScope is { } ioScope
            && SharesStreamedIo(_program, b))
        {
            // By ordinal: the layers' value names differ, their inputs and outputs correspond.
            return ShareArena(ioScope, $"streamed-{b.Kind}:{(b.Kind == BufferKind.Input ? _streamedInputs++ : _streamedOutputs++)}", b);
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

        _alloc[b] = _dev.Allocate(b.Bytes, Purpose(b));
        sharedStates?.Add(b.State!, _alloc[b]);
        return b.Bytes;
    }

    /// <summary>Whether a launch of <paramref name="program"/> may run a library GEMM (<see cref="Shaders.LibraryKernel"/>; their code is never compiled in the background).</summary>
    private static bool HasLibraryLaunches(KernelProgram program)
        => program.Launches.Concat(program.ResetLaunches).Any(l => l.Variants.Any(v => v.Kernel.IsReady && Shaders.LibraryKernel.TryParse(v.Kernel.Code, out _, out _)));

    /// <summary>
    /// Takes the cuBLASLt workspace of this segment's sharing scope on the device (<see cref="_blasWorkspace"/>); returns the bytes newly
    /// allocated. Segments of one scope run one after another (<see cref="CudaDevice.PendingOf"/>) and a segment orders its own library GEMMs
    /// (<see cref="BatchLanes"/>, <see cref="LaunchWithEdges"/>), so one workspace per scope is never used by two GEMMs at once; segments of
    /// different scopes (two compiled models) run side by side and get their own (#607). Segments compiled without a scope share the
    /// unscoped one, as they share its pending execution.
    /// </summary>
    private long AcquireBlasWorkspace()
    {
        if (_blasWorkspace is not null)
        {
            return 0;
        }

        var arenas = _dev.SharedArenas.GetOrCreateValue(_options.StateScope ?? _scopePending);
        SharedArena<CudaBuffer>? arena;
        lock (arenas)
        {
            if (!arenas.TryGetValue(BlasWorkspaceKey, out arena))
            {
                arenas[BlasWorkspaceKey] = arena = new SharedArena<CudaBuffer>();
            }
        }

        _blasWorkspace = arena.Acquire(CudaBlas.WorkspaceBytes, n => _dev.Allocate(n, "cuBLASLt workspace"), _dev.Free, out bool allocated);
        return allocated ? CudaBlas.WorkspaceBytes : 0;
    }

    /// <summary>The key of the cuBLASLt workspace in a scope's <see cref="CudaDevice.SharedArenas"/>.</summary>
    private const string BlasWorkspaceKey = "cublaslt-workspace";

    /// <summary>
    /// Whether an input or output buffer of a streamed compilation can be shared with the other streamed compilations: it holds no graph input
    /// (the caller sets those for every segment before a run, so a shared buffer would hold the last segment's).
    /// </summary>
    private static bool SharesStreamedIo(KernelProgram program, BufferDecl b)
        => b.Kind == BufferKind.Output || program.InputRefs.All(kv => kv.Value.Buffer != b || kv.Key.Kind == ValueKind.Intermediate);

    /// <summary>
    /// Takes the buffer of <paramref name="b"/> (<paramref name="bytes"/>, default its size) from the arena <paramref name="key"/> of
    /// <paramref name="scope"/> on this device; returns the bytes newly allocated.
    /// </summary>
    private long ShareArena(object scope, string key, BufferDecl b, long bytes = -1)
    {
        var arenas = _dev.SharedArenas.GetOrCreateValue(scope);
        if (!arenas.TryGetValue(key, out var arena))
        {
            arenas[key] = arena = new SharedArena<CudaBuffer>();
        }

        long size = bytes < 0 ? b.Bytes : bytes;
        var sharedArena = arena.Acquire(size, n => _dev.Allocate(n, Purpose(b)), _dev.Free, out bool allocated);
        _sharedArenas[b] = sharedArena;
        _alloc[b] = sharedArena.Buffer;
        return allocated ? size : 0;
    }

    /// <summary>
    /// Allocates a weight buffer of a sparse segment: an expert bank holds <see cref="CompileOptions.SparseExpertSlots"/> experts (shared with
    /// the model's other sparse segments on the device, by bank ordinal); constant tables (decoding grids) are the segment's own. A gathered
    /// per-expert table keeps all its rows (it is small): gathers clamp the ids to the table, and the rows past the slots stay zero, so the ids
    /// of -1 (no expert) read zeros.
    /// </summary>
    /// <exception cref="NotSupportedException">A bank is repacked or not memory-mapped.</exception>
    private long AllocateSparseWeight(BufferDecl b, int experts, IReadOnlySet<WeightInfo> tables, object scope)
    {
        if (b.Weight is null)
        {
            _alloc[b] = _dev.Allocate(b.Bytes, Purpose(b));
            return b.Bytes;
        }

        // A piece of rows of every expert of a split bank (#768) has no pointer of its own, but each expert's rows do (#1009).
        if (b.Repack != WeightRepack.None || b.InitialData is not null || b.Bytes % experts != 0 || b.Bytes != b.Weight.ByteSize
            || !WeightSourceMemory.HasPartPointers(b.Weight.Source, experts))
        {
            throw new NotSupportedException($"Sparse expert streaming: {b.Name} is repacked or not memory-mapped.");
        }

        long expertBytes = b.Bytes / experts;
        string key = "sparse:" + _sparseWeights.Count;
        _sparseWeights.Add((b, PartPointers(b.Weight.Source, experts), expertBytes));
        return ShareArena(scope, key, b, tables.Contains(b.Weight) ? b.Bytes : _options.SparseExpertSlots * expertBytes);
    }

    /// <summary>
    /// Uploads the constant tables of a sparse segment and page-locks its expert banks' mapped sources, so the selected experts' copies are
    /// asynchronous (a bank the budget or the driver refuses is copied from pageable memory).
    /// </summary>
    private void PrepareSparseWeights()
    {
        nint done;
        CudaApi.Check(CudaApi.cuEventCreate(&done, CudaApi.EventDisableTiming), "cuEventCreate");
        _streamDone = done;
        foreach (var b in _program.Buffers.Where(b => b.Kind == BufferKind.Weight && b.Weight is null && b.InitialData is not null))
        {
            // On the upload stream after the buffer's zero fill; the wait keeps the pageable array pinned until the copy is done.
            fixed (byte* data = b.InitialData)
            {
                CudaApi.Check(CudaApi.cuMemcpyHtoDAsync(_alloc[b].Pointer, data, (nuint)b.InitialData!.Length, _dev.Stream), "cuMemcpyHtoDAsync");
                _dev.Synchronize();
            }
        }

        foreach (var (b, parts, expertBytes) in _sparseWeights)
        {
            RegisterHostRange(b, staged: true, parts, expertBytes);
        }
    }

    /// <summary>The host address of each of the <paramref name="experts"/> experts of a bank (<see cref="WeightSourceMemory.PartPointer"/>).</summary>
    private static nint[] PartPointers(IWeightSource source, int experts)
    {
        var parts = new nint[experts];
        for (int e = 0; e < experts; e++)
        {
            parts[e] = WeightSourceMemory.PartPointer(source, e, experts);
        }

        return parts;
    }

    /// <summary>
    /// Page-locks the whole pages of the host range a weight stored as is reads from (<see cref="WeightSourceMemory.TryGetHostRange"/>: its
    /// mapped source, or the mapped bank a piece of rows of every expert was cut from, one registration with a holder per piece) and adds it to
    /// <see cref="_registeredWeights"/>; a range the budget or the driver refuses is copied from pageable memory. On a driver without read-only
    /// registration (#1427) a sparse compilation (<paramref name="staged"/>) still lists the weight, with an empty range, where the device
    /// reads pageable memory (<see cref="CudaDevice.HmmExpertCopies"/>, #1432): its experts (<paramref name="parts"/>) are mapped for the
    /// device here and copied by the device's host-gather kernel; else with <see cref="CudaDevice.StagedExpertCopies"/> through the device's
    /// staged copier, asynchronously all the same; otherwise the compilation is dropped (see <see cref="CopiesAsynchronously"/>). Streamed segments keep the staging uploader on the calling thread, which measured
    /// faster for their prompt passes than the copier (Qwen3.6-35B-A3B with 22 streamed layers on the RTX 4090: ~530 against ~430 prompt
    /// tok/s; docs/benchmarks/1427.md).
    /// </summary>
    private void RegisterHostRange(BufferDecl b, bool staged = false, nint[]? parts = null, long expertBytes = 0)
    {
        const long Page = 4096;
        if (b.Weight?.Source is not { } weightSource || !WeightSourceMemory.TryGetHostRange(weightSource, out nint source, out long bytes))
        {
            return;
        }

        if (weightSource.TryGetPointer() != 0)
        {
            bytes = b.Bytes;
        }

        nint start = (source + (nint)(Page - 1)) & ~(nint)(Page - 1);
        nint end = (source + (nint)bytes) & ~(nint)(Page - 1);
        bool overBudget = false;
        if (end - start >= Page && _dev.TryRegisterHost((byte*)start, end - start, out overBudget))
        {
            _registeredWeights.Add((b, start, end - start));
            return;
        }

        _dev.ExplainNoReadOnlyRegister(DiagnosticSwitches.TimingLog(_options));
        // Only what the driver refused for want of read-only registration: the mapped files. Anonymous memory the budget refused would
        // migrate to the device on the prefetch.
        if (staged && parts is not null && !overBudget && !_dev.ReadOnlyHostRegister && _dev.PageableMemoryAccess && _dev.HmmExpertCopies
            && (_gather ??= _dev.HostGather()) is not null && MapExpertsForDevice(parts, expertBytes))
        {
            _registeredWeights.Add((b, 0, 0));
            return;
        }

        if (staged && _dev.StagedExpertCopies && (_copier ??= _dev.StagedCopier()) is not null)
        {
            _registeredWeights.Add((b, 0, 0));
        }
    }

    /// <summary>
    /// Maps the experts of a bank (<paramref name="parts"/>, <paramref name="expertBytes"/> each; adjacent ones in one range) for the device
    /// (<see cref="CudaDevice.MapForDevice"/>), so the host-gather kernel reads them without page faults; false when the driver refuses.
    /// </summary>
    private bool MapExpertsForDevice(nint[] parts, long expertBytes)
    {
        lock (_dev.StreamLock)
        {
            for (int e = 0; e < parts.Length; e++)
            {
                int run = 1;
                while (e + run < parts.Length && parts[e + run] == parts[e] + (nint)(run * expertBytes))
                {
                    run++;
                }

                if (!_dev.MapForDevice(parts[e], run * expertBytes))
                {
                    return false;
                }

                e += run - 1;
            }

            _dev.Synchronize();
        }

        return true;
    }

    /// <summary>The page-locked host range of a weight (<see cref="_registeredWeights"/>), empty (0, 0) when it has none.</summary>
    private (nint Start, nint End) LockedRange(BufferDecl b)
    {
        foreach (var (buffer, start, bytes) in _registeredWeights)
        {
            if (buffer == b)
            {
                return (start, start + (nint)bytes);
            }
        }

        return (0, 0);
    }

    /// <summary>Queues the copies of the selected experts (<see cref="SparseExpertSelection.Selected"/>) of every bank into their slots on the upload stream.</summary>
    private void QueueSparseCopies()
    {
        _sparseCopies.Clear();
        foreach (var (b, parts, expertBytes) in _sparseWeights)
        {
            ulong destination = _alloc[b].Pointer;
            // A copy must not span page-locked and pageable memory: the partial pages around the registered range go apart.
            var (lockedStart, lockedEnd) = LockedRange(b);
            var selected = _sparseSelection!.Selected;
            for (int slot = 0; slot < selected.Count; slot++)
            {
                // Runs of consecutive experts adjacent in host memory go in one copy (the rows of a split bank's experts are not).
                int run = 1;
                while (slot + run < selected.Count && selected[slot + run] == selected[slot] + run
                       && parts[selected[slot + run]] == parts[selected[slot]] + (nint)(run * expertBytes))
                {
                    run++;
                }

                AddHostCopies(destination + (ulong)(slot * expertBytes), parts[selected[slot]], run * expertBytes, lockedStart, lockedEnd);
                slot += run - 1;
            }
        }

        SubmitSparseCopies();
    }

    /// <summary>
    /// Queues <see cref="_sparseCopies"/> on the upload stream: the page-locked ones in one batched call where the driver has it (a decode
    /// step's split pass copies 3 banks x ~4 experts; one call per copy cost ~4 µs of the host's critical path each), the others one by one.
    /// </summary>
    /// <param name="hostGather">
    /// Whether pageable copies may go to <see cref="_gather"/>: false for the expert cache's slots (<see cref="CopyDiskChunk"/>), anonymous
    /// memory the GPU must not fault on (its pages would migrate).
    /// </param>
    private void SubmitSparseCopies(bool hostGather = true)
    {
        var gather = hostGather ? _gather : null;
        int batched = 0;
        Span<ulong> destinations = stackalloc ulong[MaxBatchedCopies];
        Span<ulong> sources = stackalloc ulong[MaxBatchedCopies];
        Span<nuint> sizes = stackalloc nuint[MaxBatchedCopies];
        foreach (var (destination, source, bytes, locked) in _sparseCopies)
        {
            if (!locked && gather is not null)
            {
                gather.Add(destination, (nint)source, (long)bytes);
                continue;
            }

            if (!locked && _copier is { } copier)
            {
                copier.Add(destination, (nint)source, (long)bytes);
                continue;
            }

            if (!locked || !_dev.BatchesCopies || batched == MaxBatchedCopies)
            {
                CudaApi.Check(CudaApi.cuMemcpyHtoDAsync(destination, (void*)source, bytes, _dev.Stream), "cuMemcpyHtoDAsync");
                continue;
            }

            destinations[batched] = destination;
            sources[batched] = source;
            sizes[batched] = bytes;
            batched++;
        }

        gather?.Flush();
        _copier?.Flush();
        if (batched == 0)
        {
            return;
        }

        var attributes = new MemcpyAttributes { SourceAccessOrder = CudaApi.MemcpySourceAccessOrderStream };
        nuint attributeIndex = 0;
        int result;
        fixed (ulong* d = destinations, s = sources)
        fixed (nuint* n = sizes)
        {
            result = CudaApi.cuMemcpyBatchAsync(d, s, n, (nuint)batched, &attributes, &attributeIndex, 1, _dev.Stream);
        }

        if (result == 0)
        {
            return;
        }

        // A driver without batched copies of this form: copy one by one from now on.
        _dev.RefuseBatchedCopies();
        for (int i = 0; i < batched; i++)
        {
            CudaApi.Check(CudaApi.cuMemcpyHtoDAsync(destinations[i], (void*)sources[i], sizes[i], _dev.Stream), "cuMemcpyHtoDAsync");
        }
    }

    /// <summary>
    /// Page-locks the mapped source of every streamed weight stored as is (no repack), the whole pages inside it, so that
    /// <see cref="BeginStreaming()"/> copies it asynchronously; weights the budget or the driver refuses go through staging memory. A piece
    /// of rows of every expert of a split bank (#768) locks the bank it was cut from and copies each expert's rows from there (#1009).
    /// </summary>
    private void RegisterStreamedSources()
    {
        nint done;
        CudaApi.Check(CudaApi.cuEventCreate(&done, CudaApi.EventDisableTiming), "cuEventCreate");
        _streamDone = done;
        var banks = StreamedExpertBanks.Of(Segment);
        if (_streamedDisk.Count > 0)
        {
            nint copied;
            CudaApi.Check(CudaApi.cuEventCreate(&copied, CudaApi.EventDisableTiming), "cuEventCreate");
            _diskCopyDone = copied;
            // The cache's slots page-locked for this device, so the copies of a chunk are asynchronous and need no staging.
            _options.DiskExperts!.PinFor(_dev, (start, bytes) => _dev.TryRegisterHost((byte*)start, bytes, committed: true), start => _dev.UnregisterHost((byte*)start));
        }

        foreach (var b in _streamedWeights)
        {
            if (b.Repack != WeightRepack.None || b.InitialData is not null || b.Weight?.Source is not { } source || _streamedDisk.Any(d => d.Buffer == b))
            {
                continue;
            }

            // A piece of rows of every expert of a split bank (#768) has no pointer of its own; each expert's rows lie in the mapped bank (#1009).
            bool bank = banks.TryGetValue(b.Weight, out int experts) && b.Bytes == b.Weight.ByteSize && b.Bytes % experts == 0
                && WeightSourceMemory.HasPartPointers(source, experts);
            if (bank)
            {
                _streamedBanks[b] = experts;
                _bankParts[b] = PartPointers(source, experts);
            }
            else if (source.TryGetPointer() == 0)
            {
                continue;
            }

            RegisterHostRange(b);
        }
    }

    /// <inheritdoc />
    /// <remarks>
    /// Weights in page-locked mapped memory are queued as asynchronous copies on the upload stream (they overlap the work running on the
    /// other streams); the others pass through the device's staging buffers, which takes the calling thread.
    /// </remarks>
    public void BeginStreaming()
    {
        if (_sparse is not null && !_streaming)
        {
            _dev.Enter();
            lock (_dev.StreamLock)
            {
                QueueSparseCopies();
                CudaApi.Check(CudaApi.cuEventRecord(_streamDone, _dev.Stream), "cuEventRecord");
            }

            _streaming = true;
            return;
        }

        QueueStreamedCopies([]);
    }

    /// <inheritdoc />
    /// <remarks>True when an expert bank of the streamed weights is mapped in its stored layout (its experts are copied apart).</remarks>
    public bool StreamsSelectedExperts => _sparse is null && (_streamedBanks.Count > 0 || _streamedDisk.Count > 0);

    /// <inheritdoc />
    /// <remarks>Repacked banks and every other weight are copied whole.</remarks>
    public void BeginStreaming(ReadOnlySpan<int> expertIds)
    {
        if (!StreamsSelectedExperts)
        {
            BeginStreaming();
            return;
        }

        QueueStreamedCopies(expertIds, selected: true);
    }

    /// <summary>
    /// Queues the copies of the streamed weights on the upload stream: with <paramref name="selected"/>, of the expert banks
    /// (<see cref="_streamedBanks"/>) only the experts <paramref name="expertIds"/> names, in runs of consecutive experts.
    /// </summary>
    private void QueueStreamedCopies(ReadOnlySpan<int> expertIds, bool selected = false)
    {
        if (_streamedWeights.Count == 0 || _streaming || WeightsResident)
        {
            return;
        }

        var timer = Stopwatch.StartNew();
        long selectedBytes = 0;
        int usedExperts = 0;
        _dev.Enter();
        if (_streamedDisk.Count > 0)
        {
            // Before the stream lock: it waits for the disk. Its copies are on the upload stream ahead of the others.
            selectedBytes += CopyDiskExperts(expertIds, selected, out usedExperts);
        }

        lock (_dev.StreamLock)
        {
            var registered = _registeredWeights.Select(r => r.Buffer).ToHashSet();
            var staged = _streamedWeights.Where(b => !registered.Contains(b) && _streamedDisk.All(d => d.Buffer != b)).ToList();
            if (staged.Count > 0)
            {
                long largestRow = staged.Where(b => b.Repack != WeightRepack.None).Select(b => WeightRepacker.RowBytes(b.Repack, b.RepackRowElements)).DefaultIfEmpty(1).Max();
                var uploader = _dev.StreamUploader(largestRow);
                foreach (var buffer in staged)
                {
                    if (selected && _streamedBanks.TryGetValue(buffer, out int experts))
                    {
                        usedExperts = MarkUsedExperts(expertIds, experts);
                        selectedBytes += UploadSelectedExperts(uploader, buffer, buffer.Bytes / experts);
                        continue;
                    }

                    uploader.Upload(buffer, _alloc[buffer]);
                }
            }

            _sparseCopies.Clear();
            foreach (var (buffer, start, bytes) in _registeredWeights)
            {
                nint source = buffer.Weight!.Source.TryGetPointer();
                if (_streamedBanks.TryGetValue(buffer, out int experts) && (selected || source == 0))
                {
                    // A piece of rows of every expert of a split bank has no one range: all its experts are copied apart.
                    int used = MarkUsedExperts(expertIds, experts, all: !selected);
                    usedExperts = selected ? used : usedExperts;
                    selectedBytes += QueueSelectedExperts(buffer, start, start + (nint)bytes, buffer.Bytes / experts);
                    continue;
                }

                // The partial pages around the registered range are copied from pageable memory, still on the upload stream.
                AddHostCopies(_alloc[buffer].Pointer, source, buffer.Bytes, start, start + (nint)bytes);
                selectedBytes += buffer.Bytes;
            }

            SubmitSparseCopies();
            CudaApi.Check(CudaApi.cuEventRecord(_streamDone, _dev.Stream), "cuEventRecord");
        }

        _streaming = true;
        if (DiagnosticSwitches.TimingLog(_options) is { } timingLog)
        {
            long total = _streamedWeights.Sum(b => b.Bytes);
            string experts = selected ? $", {usedExperts} experts of {_streamedBanks.Values.Concat(_streamedDisk.Select(d => d.Tensor.Experts)).Max()} selected" : "";
            experts += _streamedDisk.Count > 0 ? $", {_streamedDisk.Count} banks from the expert cache" : "";
            timingLog($"[stream] segment {Segment.Index}: {total / 1e9:F2} GB queued in {timer.Elapsed.TotalMilliseconds:F1} ms ({selectedBytes / 1e9:F2} GB copied{experts})");
        }
    }

    /// <summary>
    /// Fills the banks on disk (<see cref="_streamedDisk"/>) with the experts a pass selects from the expert cache's slots
    /// (<see cref="Runtime.Experts.StreamedDiskBanks.Fill"/>): each chunk's copies go on the upload stream and are waited for.
    /// Returns the bytes copied; <paramref name="usedExperts"/> the experts of the bank with the most.
    /// </summary>
    private long CopyDiskExperts(ReadOnlySpan<int> expertIds, bool selected, out int usedExperts)
    {
        long bytes = 0;
        (_, usedExperts) = Runtime.Experts.StreamedDiskBanks.Fill(_options.DiskExperts!, _streamedDisk, expertIds, selected, (bank, experts) => bytes += CopyDiskChunk(bank, experts));
        return bytes;
    }

    /// <summary>
    /// Copies <paramref name="experts"/> of a bank on disk from their cache slots (<see cref="Runtime.Experts.StreamedDiskBank{TBuffer}.Slots"/>,
    /// held by the caller) to their places in the bank on the upload stream and waits for the copies; returns the bytes.
    /// </summary>
    private long CopyDiskChunk(Runtime.Experts.StreamedDiskBank<BufferDecl> bank, int[] experts)
    {
        long expertBytes = bank.Buffer.Bytes / bank.Tensor.Experts;
        bool pinned = _options.DiskExperts!.IsPinnedFor(_dev, bank.Tensor);
        lock (_dev.StreamLock)
        {
            _sparseCopies.Clear();
            foreach (int e in experts)
            {
                _sparseCopies.Add((_alloc[bank.Buffer].Pointer + (ulong)(e * expertBytes), (ulong)bank.Slots[e], (nuint)expertBytes, pinned));
            }

            SubmitSparseCopies(hostGather: false);
            CudaApi.Check(CudaApi.cuEventRecord(_diskCopyDone, _dev.Stream), "cuEventRecord");
        }

        CudaApi.Check(CudaApi.cuEventSynchronize(_diskCopyDone), "cuEventSynchronize");
        return experts.Length * expertBytes;
    }

    /// <inheritdoc />
    public IReadOnlyList<(ulong Start, long ExpertBytes)> DiskBankRanges => _streamedDisk.Count > 0 && _streamedDisk.Count == _streamedWeights.Count
        ? [.. _streamedDisk.Select(d => (_alloc[d.Buffer].Pointer, d.Buffer.Bytes / d.Tensor.Experts))]
        : [];

    /// <inheritdoc />
    public int DiskBankExperts => _streamedDisk.Count > 0 ? _streamedDisk[0].Tensor.Experts : 0;

    /// <inheritdoc />
    /// <remarks>Bank by bank, a chunk of the cache at a time (<see cref="Runtime.Experts.ExpertStore.ChunkExperts"/>), each chunk held while it is copied.</remarks>
    public void FillDiskExperts(ReadOnlySpan<int> experts)
    {
        var store = _options.DiskExperts!;
        int[] all = experts.ToArray();
        _dev.Enter();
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

    /// <summary>Sets <see cref="_usedExperts"/> to the experts of a bank of <paramref name="experts"/> that <paramref name="expertIds"/> names; returns their count.</summary>
    private int MarkUsedExperts(ReadOnlySpan<int> expertIds, int experts, bool all = false)
    {
        if (_usedExperts.Length < experts)
        {
            _usedExperts = new bool[experts];
        }

        var used = _usedExperts.AsSpan(0, experts);
        if (all)
        {
            used.Fill(true);
            return experts;
        }

        used.Clear();
        int count = 0;
        foreach (int id in expertIds)
        {
            if ((uint)id < (uint)experts && !used[id])
            {
                used[id] = true;
                count++;
            }
        }

        return count;
    }

    /// <summary>
    /// Adds the copies of the experts <see cref="MarkUsedExperts"/> marked of a bank to <see cref="_sparseCopies"/>, at their places in the
    /// bank's memory; returns the bytes.
    /// </summary>
    private long QueueSelectedExperts(BufferDecl bank, nint lockedStart, nint lockedEnd, long expertBytes)
    {
        var parts = _bankParts[bank];
        int experts = parts.Length;
        long bytes = 0;
        for (int e = 0; e < experts; e++)
        {
            if (!_usedExperts[e])
            {
                continue;
            }

            // Runs of experts adjacent in host memory go in one copy (the rows of a split bank's experts are not).
            int run = 1;
            while (e + run < experts && _usedExperts[e + run] && parts[e + run] == parts[e] + (nint)(run * expertBytes))
            {
                run++;
            }

            AddHostCopies(_alloc[bank].Pointer + (ulong)(e * expertBytes), parts[e], run * expertBytes, lockedStart, lockedEnd);
            bytes += run * expertBytes;
            e += run - 1;
        }

        return bytes;
    }

    /// <summary>Copies the experts <see cref="MarkUsedExperts"/> marked of a bank through the staging buffers; returns the bytes.</summary>
    private long UploadSelectedExperts(CudaWeightUploader uploader, BufferDecl bank, long expertBytes)
    {
        int experts = (int)(bank.Bytes / expertBytes);
        long bytes = 0;
        for (int e = 0; e < experts; e++)
        {
            int run = 0;
            while (e + run < experts && _usedExperts[e + run])
            {
                run++;
            }

            if (run > 0)
            {
                uploader.Upload(bank, _alloc[bank], e * expertBytes, (e + run) * expertBytes);
                bytes += run * expertBytes;
                e += run;
            }
        }

        return bytes;
    }

    /// <summary>
    /// Adds the copies of <paramref name="bytes"/> bytes from host address <paramref name="source"/> to <paramref name="destination"/> to
    /// <see cref="_sparseCopies"/>: a copy must not span page-locked and pageable memory, so the range is cut at the registered range
    /// [<paramref name="lockedStart"/>, <paramref name="lockedEnd"/>) (empty when both are 0).
    /// </summary>
    private void AddHostCopies(ulong destination, nint source, long bytes, nint lockedStart, nint lockedEnd)
    {
        nint from = source;
        nint to = source + (nint)bytes;
        foreach (nint cut in (ReadOnlySpan<nint>)[lockedStart, lockedEnd, to])
        {
            if (cut > from && from < to)
            {
                nint end = cut < to ? cut : to;
                bool locked = from >= lockedStart && end <= lockedEnd;
                _sparseCopies.Add((destination + (ulong)(from - source), (ulong)from, (nuint)(end - from), locked));
                from = end;
            }
        }
    }

    /// <inheritdoc />
    /// <remarks>
    /// False also drops a copy <see cref="BeginStreaming()"/> queued that no execution consumed: the memory has been overwritten since
    /// (another streamed segment of the memory copied in after it), so the next <see cref="BeginStreaming()"/> copies again. The copies of
    /// the memory all go on the upload stream, so the new one lands after the dropped one.
    /// </remarks>
    public bool WeightsResident
    {
        get => _weightsResident;
        set
        {
            _weightsResident = value;
            if (!value && _sparse is null)
            {
                _streaming = false;
            }
        }
    }

    private bool _weightsResident;

    /// <inheritdoc />
    /// <remarks>
    /// A sparse compilation copies asynchronously when the mapped sources of all its expert banks are page-locked or go through the device's
    /// staged copier (copies from pageable memory return only after the driver staged them); the small per-expert tables may stay pageable.
    /// </remarks>
    public bool CopiesAsynchronously => _sparse is not { } sparse
        || _sparseWeights.All(w => sparse.Tables.Contains(w.Buffer.Weight!) || _registeredWeights.Any(r => r.Buffer == w.Buffer));

    /// <summary>
    /// Makes this segment's stream wait for the streamed weights' copies, starting them when <see cref="BeginStreaming()"/> did not and the
    /// weights are not <see cref="WeightsResident"/> (the wait then is for their last copy, normally long done).
    /// </summary>
    private void StreamWeights()
    {
        BeginStreaming();
        CudaApi.Check(CudaApi.cuStreamWaitEvent(_stream, _streamDone, 0), "cuStreamWaitEvent");
        _streaming = false;
    }

    /// <summary>Device layout of a weight buffer in <see cref="WeightBufferKey"/>: empty for the bytes as stored, else the repack.</summary>
    private static string LayoutName(BufferDecl b) => b.Repack == WeightRepack.None ? "" : $"cuda:{b.Repack}:{b.RepackRowElements}";

    /// <summary>Copies the weights and constants into their buffers through pinned staging memory.</summary>
    private void UploadWeights()
    {
        var weights = _program.Buffers.Where(b => b.Kind == BufferKind.Weight && (!_leases.TryGetValue(b, out var l) || l.MustFill)).ToList();
        var ct = _options.CancellationToken;
        if (weights.Count > 0)
        {
            var materialized = WeightMaterialization.Start(weights, ct);
            var progress = new LoadProgressCounter(_options.Progress, LoadStage.Uploading, weights.Sum(b => b.Bytes), _dev.Info.Name);
            try
            {
                long largestRow = weights.Where(b => b.Repack != WeightRepack.None).Select(b => WeightRepacker.RowBytes(b.Repack, b.RepackRowElements)).DefaultIfEmpty(1).Max();
                using var uploader = new CudaWeightUploader(_dev, weights.Sum(b => b.Bytes), largestRow);
                foreach (var buffer in weights)
                {
                    ct.ThrowIfCancellationRequested();
                    uploader.Upload(buffer, _alloc[buffer]);
                    materialized.Uploaded(buffer);
                    progress.Add(buffer.Bytes);
                }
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

    // ---- I/O ---------------------------------------------------------------------------------
    /// <inheritdoc />
    /// <exception cref="ArgumentException">The data exceeds the size compiled for (see <see cref="CompileOptions.MaxTokens"/>).</exception>
    public void SetInput(Value value, ReadOnlySpan<byte> data)
    {
        try
        {
            SetInputCore(value, data);
        }
        catch (CudaException e)
        {
            throw ExecutionFailure(e);
        }
    }

    /// <summary>The body of the public method of the same name without the <c>Core</c> suffix.</summary>
    private void SetInputCore(Value value, ReadOnlySpan<byte> data)
    {
        if (!_program.InputRefs.TryGetValue(value, out var r))
        {
            return;
        }

        WaitForCompletion();
        if (_sparse is { } sparse && value == sparse.Ids)
        {
            data = _sparseSelection!.Remap(data);
        }

        var a = _alloc[r.Buffer];
        if (data.Length > a.Bytes - r.ByteOffset)
        {
            throw new ArgumentException($"Input {value.Name}: {data.Length} bytes exceeds the compiled maximum ({r.Buffer.Bytes}). Increase CompileOptions.MaxTokens.");
        }

        if (data.IsEmpty)
        {
            return;
        }

        _dev.Enter();
        // The input buffer may be memory another segment's pending execution uses (shared activations); the copies below are ordered on
        // this segment's stream only.
        if (_scopePending.Value is { } other && other != this)
        {
            other.WaitForCompletion();
        }

        long capacity = 0;
        byte* staged = _stagedInputs.Contains(value) ? null : _staging.Get(value, r.MaxBytes, out capacity);
        if (staged != null && data.Length <= capacity)
        {
            data.CopyTo(new Span<byte>(staged, data.Length));
            CudaApi.Check(CudaApi.cuMemcpyHtoDAsync(a.Pointer + (ulong)r.ByteOffset, staged, (nuint)data.Length, _stream), "cuMemcpyHtoDAsync");
            _stagedInputs.Add(value);
            return;
        }

        // Never a copy on the legacy stream (cuMemcpyHtoD): it waits for every blocking stream of the context and fails while another
        // thread captures a graph on one. The copy goes on this segment's stream after its staged copies, and the wait keeps the caller's
        // pageable memory free to reuse on return.
        fixed (byte* source = data)
        {
            CudaApi.Check(CudaApi.cuMemcpyHtoDAsync(a.Pointer + (ulong)r.ByteOffset, source, (nuint)data.Length, _stream), "cuMemcpyHtoDAsync");
            Synchronize($"the upload of input {value.Name}");
        }
    }

    /// <inheritdoc />
    /// <remarks>
    /// The producer's output buffer is copied into the input buffer on the device at the start of each execution, unless both are the same
    /// memory (<see cref="CompileOptions.SegmentIo"/>).
    /// </remarks>
    public bool TryForwardFrom(Value input, ICompiledSegment producer)
    {
        if (producer is not CudaSegment source || source._dev != _dev
            || !_program.InputRefs.TryGetValue(input, out var r) || !source._program.OutputRefs.TryGetValue(input, out var o))
        {
            return false;
        }

        _forwarded[r.Buffer] = (source._alloc[o.Buffer], o.ByteOffset - r.ByteOffset);
        return true;
    }

    /// <inheritdoc />
    /// <remarks>
    /// One <c>cuMemcpyDtoDAsync</c> on this segment's stream after both segments' pending work (and their scopes'), then a wait for it, so
    /// the producer's next execution cannot overwrite the bytes before they are copied (the two segments may run on different streams).
    /// </remarks>
    public bool TryCopyInputFrom(Value input, long inputByteOffset, ICompiledSegment producer, Value output, long outputByteOffset, long bytes)
    {
        if (producer is not CudaSegment source || source._dev != _dev || (_sparse is { } sparse && input == sparse.Ids)
            || !_program.InputRefs.TryGetValue(input, out var r) || !source._program.OutputRefs.TryGetValue(output, out var o)
            || inputByteOffset < 0 || outputByteOffset < 0 || bytes < 0
            || inputByteOffset + bytes > _alloc[r.Buffer].Bytes - r.ByteOffset
            || outputByteOffset + bytes > source._alloc[o.Buffer].Bytes - o.ByteOffset)
        {
            return false;
        }

        if (bytes == 0)
        {
            return true;
        }

        try
        {
            source.WaitForCompletion();
            WaitForCompletion();
            _dev.Enter();
            foreach (var pending in new[] { source._scopePending.Value, _scopePending.Value })
            {
                if (pending is not null && pending != this)
                {
                    pending.WaitForCompletion();
                }
            }

            ulong from = source._alloc[o.Buffer].Pointer + (ulong)(o.ByteOffset + outputByteOffset);
            ulong to = _alloc[r.Buffer].Pointer + (ulong)(r.ByteOffset + inputByteOffset);
            CudaApi.Check(CudaApi.cuMemcpyDtoDAsync(to, from, (nuint)bytes, _stream), "cuMemcpyDtoDAsync");
            Synchronize($"the device copy into input {input.Name}");
        }
        catch (CudaException e)
        {
            throw ExecutionFailure(e);
        }

        return true;
    }

    /// <inheritdoc />
    public void GetOutput(Value value, Span<byte> destination) => GetOutput(value, 0, destination);

    /// <inheritdoc />
    public void GetOutput(Value value, long byteOffset, Span<byte> destination)
    {
        try
        {
            GetOutputCore(value, byteOffset, destination);
        }
        catch (CudaException e)
        {
            throw ExecutionFailure(e);
        }
    }

    /// <summary>The body of the public method of the same name without the <c>Core</c> suffix.</summary>
    private void GetOutputCore(Value value, long byteOffset, Span<byte> destination)
    {
        if (destination.IsEmpty)
        {
            return;
        }

        var r = _program.OutputRefs[value];
        WaitForCompletion();
        if (_stagedOutputs.TryGetValue(value, out long staged) && byteOffset + destination.Length <= staged)
        {
            new ReadOnlySpan<byte>(_staging.Get(value, r.MaxBytes, out _) + byteOffset, destination.Length).CopyTo(destination);
            return;
        }

        _dev.Enter();
        // The output buffer may be memory another segment's pending execution writes (shared activations); the copy is ordered on this
        // segment's stream only (never on the legacy stream, see SetInput).
        if (_scopePending.Value is { } other && other != this)
        {
            other.WaitForCompletion();
        }

        fixed (byte* target = destination)
        {
            CudaApi.Check(CudaApi.cuMemcpyDtoHAsync(target, _alloc[r.Buffer].Pointer + (ulong)(r.ByteOffset + byteOffset), (nuint)destination.Length, _stream), "cuMemcpyDtoHAsync");
            Synchronize($"the download of output {value.Name}");
        }
    }

    // ---- execution ---------------------------------------------------------------------------
    /// <inheritdoc />
    public void Execute(RunParameters parameters) => Execute(parameters, s_noSkips);

    /// <inheritdoc />
    /// <remarks>The small outputs not in <paramref name="skipDownloads"/> are downloaded after the launches, on the stream (see <see cref="CudaHostStaging"/>).</remarks>
    public void Execute(RunParameters parameters, IReadOnlySet<Value> skipDownloads)
    {
        try
        {
            ExecuteCore(parameters, skipDownloads);
        }
        catch (CudaException e)
        {
            throw ExecutionFailure(e);
        }
    }

    /// <summary>The body of the public method of the same name without the <c>Core</c> suffix.</summary>
    private void ExecuteCore(RunParameters parameters, IReadOnlySet<Value> skipDownloads)
    {
        foreach (var (name, slot) in _program.ScalarSlots)
        {
            _runtimeSlots[slot] = parameters.Scalars.TryGetValue(name, out var v) ? (uint)v
                : throw new ArgumentException($"Runtime scalar '{name}' not provided.");
        }

        WaitForCompletion();
        if (_scopePending.Value is { } other && other != this)
        {
            other.WaitForCompletion();   // its outputs may be this segment's forwarded inputs or shared state
        }

        _stagedInputs.Clear();
        _stagedOutputs.Clear();
        long started = Stopwatch.GetTimestamp();
        _dev.Enter();
        if (_streamedWeights.Count > 0 || _sparse is not null)
        {
            StreamWeights();
        }

        var bindings = new Bindings(RecordingSymbols(parameters));
        var downloads = Downloads(bindings, skipDownloads);
        var key = RecordingKey(bindings, downloads);
        var (launches, trial, placement) = Placement(key);
        key = PlacementKey(key, placement);
        long recordStart = Stopwatch.GetTimestamp();
        bool recorded = false;
        if (!_recorded.TryGetValue(key, out var recording))
        {
            QueueInputCopies(bindings);
            recorded = true;
            CheckWithinCompiledBounds(bindings);
            EvictOldestRecording();
            // A shape's first run is launched launch by launch anyway: each launch goes out as soon as it is resolved, so the device
            // starts while the rest is still being recorded (mixed serving steps of a new row count record ~700 launches).
            recording = Record(launches, bindings, launch: !Profile);
            _recorded[key] = recording;
            if (DiagnosticSwitches.Trace)
            {
                Console.Error.WriteLine($"[cuda] recorded {key}: {recording.Length} launches");
            }
        }

        _lastExecuted[key] = ++_executions;
        long recordEnd = Stopwatch.GetTimestamp();
        _replayed = false;
        double recordMs = recorded ? Stopwatch.GetElapsedTime(recordStart, recordEnd).TotalMilliseconds : 0;
        if (Profile)
        {
            if (!recorded)
            {
                QueueInputCopies(bindings);
            }

            long profiledStart = Stopwatch.GetTimestamp();
            RunProfiled(recording, key);
            _lastRunTimings = new SegmentRunTimings(_lastGpuMs, recordMs, Stopwatch.GetElapsedTime(started, profiledStart).TotalMilliseconds - recordMs,
                Stopwatch.GetElapsedTime(profiledStart).TotalMilliseconds, recorded, false);
            PublishProducedSymbols(parameters);
            return;
        }

        if (recorded)
        {
            _graphs.TryGetValue(key, out var first);
            _graphs[key] = first with { Runs = first.Runs + 1 };
            CudaApi.Check(CudaApi.cuEventRecord(_end, _stream), "cuEventRecord");
            QueueDownloads(downloads);
            MarkPending("the launches of segment " + Segment.Index);
        }
        else
        {
            RunStep(recording, key, bindings, downloads);
        }

        _pendingPlacement = trial is not null && _replayed ? (trial, placement) : null;

        foreach (var (value, _, bytes) in downloads)
        {
            _stagedOutputs[value] = bytes;
        }

        _pendingTimings = new SegmentRunTimings(0, recordMs, Stopwatch.GetElapsedTime(started).TotalMilliseconds - recordMs, 0, recorded, _replayed);
        _scopePending.Value = this;
        if (_program.ProducedSymbols.Count > 0 || DiagnosticSwitches.SyncEachLaunch)
        {
            WaitForCompletion();   // the counts are read back now
        }

        PublishProducedSymbols(parameters);
    }

    /// <summary>
    /// The small outputs the caller reads (not in <paramref name="skipDownloads"/>) that fit their staging buffers, each with the buffer and
    /// the bytes the execution downloads into it after its launches.
    /// </summary>
    private List<(Value Value, nint Staging, long Bytes)> Downloads(Bindings bindings, IReadOnlySet<Value> skipDownloads)
    {
        var downloads = new List<(Value, nint, long)>(_program.OutputRefs.Count);
        foreach (var (value, r) in _program.OutputRefs)
        {
            if (skipDownloads.Contains(value))
            {
                continue;
            }

            long bytes = Math.Min(r.UsedBytes(bindings), _alloc[r.Buffer].Bytes - r.ByteOffset);
            long capacity = 0;
            byte* staged = bytes > 0 ? _staging.Get(value, r.MaxBytes, out capacity) : null;
            if (staged != null && bytes <= capacity)
            {
                downloads.Add((value, (nint)staged, bytes));
            }
        }

        return downloads;
    }

    /// <summary>
    /// The launches an execution of recording <paramref name="key"/> runs: the program's, or while a <see cref="PlacementTrial"/> runs (the
    /// program has arena placement alternatives, #608, and the recording's own graph has replayed) the next placement in turn, then the
    /// chosen one. Once chosen, the other placements' recordings and graphs are released.
    /// </summary>
    private (IReadOnlyList<KernelLaunch> Launches, PlacementTrial? Trial, int Placement) Placement(string key)
    {
        var alternatives = _program.PlacementAlternatives;
        if (alternatives.Count == 0 || Profile || !_dev.LaunchGraphs || DiagnosticSwitches.SyncEachLaunch)
        {
            return (_program.Launches, null, 0);
        }

        if (!_placementTrials.TryGetValue(key, out var trial))
        {
            // A shape that comes back: its graph has run (step shapes that come and go never pay for the other placements' captures).
            if (!_graphs.TryGetValue(key, out var entry) || entry.Exec == 0 || entry.Runs < 3)
            {
                return (_program.Launches, null, 0);
            }

            _placementTrials[key] = trial = new PlacementTrial(alternatives.Count + 1);
        }

        int placement = trial.Next();
        if (trial.Chosen >= 0 && !trial.Released)
        {
            trial.Released = true;
            for (int p = 0; p <= alternatives.Count; p++)
            {
                if (p != trial.Chosen)
                {
                    string other = PlacementKey(key, p);
                    _recorded.Remove(other);
                    _lastExecuted.Remove(other);
                    DestroyGraph(other);
                }
            }

            if (DiagnosticSwitches.Trace)
            {
                Console.Error.WriteLine($"[cuda] segment {Segment.Index} {key}: arena placement {trial.Chosen} of {alternatives.Count + 1} "
                    + $"(GPU ms {string.Join(" / ", trial.Best.Select(b => b == double.MaxValue ? "-" : b.ToString("F4", System.Globalization.CultureInfo.InvariantCulture)))})");
            }
        }

        return (placement == 0 ? _program.Launches : alternatives[placement - 1], trial.Chosen >= 0 ? null : trial, placement);
    }

    /// <summary>The recording key of <paramref name="placement"/> of recording <paramref name="key"/> (the program's own placement: the key itself).</summary>
    private static string PlacementKey(string key, int placement) => placement == 0 ? key : $"{key}|placement{placement}";

    /// <summary>The recording key's part for the downloads: the indices of the outputs downloaded, when that is not every output.</summary>
    /// <summary>The key of a step's recording: its symbol bindings and, since the downloads are part of a step's graph, the outputs it skips.</summary>
    private string RecordingKey(Bindings bindings, List<(Value Value, nint Staging, long Bytes)> downloads)
        => string.Join(",", _program.Symbols.Select(s => $"{s}={bindings[s]}")) + DownloadKey(downloads);

    /// <inheritdoc />
    /// <remarks>
    /// Records the step's launches (variants, grids, arguments, barrier placement) without launching them, kept like those of executed
    /// steps: the first execution of the shape then launches the recording at once instead of selecting every launch's variant first
    /// (2-5 ms of an 8B model's step), the second captures its graph.
    /// </remarks>
    public void Prepare(RunParameters parameters, IReadOnlySet<Value> skipDownloads)
    {
        try
        {
            PrepareCore(parameters, skipDownloads);
        }
        catch (CudaException e)
        {
            throw ExecutionFailure(e);
        }
    }

    /// <summary>The body of the public method of the same name without the <c>Core</c> suffix.</summary>
    private void PrepareCore(RunParameters parameters, IReadOnlySet<Value> skipDownloads)
    {
        if (Profile)
        {
            return;
        }

        var bindings = new Bindings(RecordingSymbols(parameters));
        var key = RecordingKey(bindings, Downloads(bindings, skipDownloads));
        if (_recorded.ContainsKey(key))
        {
            return;
        }

        CheckWithinCompiledBounds(bindings);
        EvictOldestRecording();
        _dev.Enter();
        _recorded[key] = Record(_program.Launches, bindings);
        _lastExecuted[key] = ++_executions;
    }

    private string DownloadKey(List<(Value Value, nint Staging, long Bytes)> downloads)
    {
        if (downloads.Count == _program.OutputRefs.Count)
        {
            return "";
        }

        var downloaded = downloads.Select(d => d.Value).ToHashSet();
        return "|" + string.Join(",", _program.OutputRefs.Keys.Select((v, i) => (v, i)).Where(p => downloaded.Contains(p.v)).Select(p => p.i));
    }

    /// <summary>Queues the downloads into the staging buffers, on the stream after the launches.</summary>
    private void QueueDownloads(List<(Value Value, nint Staging, long Bytes)> downloads)
    {
        foreach (var (value, staging, bytes) in downloads)
        {
            var r = _program.OutputRefs[value];
            CudaApi.Check(CudaApi.cuMemcpyDtoHAsync((void*)staging, _alloc[r.Buffer].Pointer + (ulong)r.ByteOffset, (nuint)bytes, _stream), "cuMemcpyDtoHAsync");
        }
    }

    /// <summary>
    /// Queues the copies an execution makes before its launches: the runtime scalars from their page-locked slots, then the inputs forwarded
    /// from other segments' outputs (a step's graph holds them, see <see cref="RunStep"/>).
    /// </summary>
    private void QueueInputCopies(Bindings bindings)
    {
        if (_program.ScalarSlots.Count > 0)
        {
            CudaApi.Check(CudaApi.cuMemcpyHtoDAsync(_alloc[_program.RuntimeBuffer].Pointer, _runtimeSlots, RuntimeSlots * sizeof(uint), _stream), "cuMemcpyHtoDAsync");
        }

        CopyForwardedInputs(bindings);
    }

    /// <summary>Marks the execution just queued as pending: timed by <see cref="_start"/> / <see cref="_end"/>, submitted now.</summary>
    private void MarkPending(string what)
    {
        _pendingTimed = true;
        _submitted = Stopwatch.GetTimestamp();
        _pending = what;
    }

    /// <summary>
    /// Sleeps through most of a long execution instead of spinning in <c>cuStreamSynchronize</c> for all of it (#1653): until
    /// <see cref="SleepWaitMarginMs"/> before the end the last execution's GPU time predicts, while the stream still runs, in 1 ms
    /// sleeps; the synchronize then spins only for the rest. A thread that spins for a whole step uses up its CPU share, so on a host
    /// whose CPUs other processes keep busy the kernel preempts it for a time slice (3-6 ms), often right when the GPU finished, and
    /// the GPU waits for the next submission (gpt-oss-20b serving at 64 streams, RTX 4090, 2x CPU oversubscription: 2.4 of 13.3 ms per
    /// step). A thread that slept most of the step runs at once when it wakes up. Executions predicted shorter than
    /// <see cref="SleepWaitMinMs"/> spin as before (a sleep's granularity, ~1.1 ms, would cost more than it saves); a step shorter
    /// than predicted is noticed by the next query, at most one sleep late. <c>SHARPLIGHT_CUDA_SLEEP_WAIT=0</c> spins always.
    /// </summary>
    private void SleepWhileRunning()
    {
        if (!DiagnosticSwitches.SleepWait || _lastGpuMs < SleepWaitMinMs)
        {
            return;
        }

        double sleepUntil = _lastGpuMs - SleepWaitMarginMs;
        while (Stopwatch.GetElapsedTime(_submitted).TotalMilliseconds < sleepUntil && CudaApi.cuStreamQuery(_stream) == CudaApi.ErrorNotReady)
        {
            Thread.Sleep(1);
        }
    }

    /// <summary>
    /// Waits for the submitted execution, if any: checks it for errors and records its GPU time and the host's wait
    /// (<see cref="LastRunTimings"/>). Thread-safe (several threads may read outputs at once).
    /// </summary>
    private void WaitForCompletion()
    {
        if (Volatile.Read(ref _pending) is null)
        {
            return;
        }

        lock (_completion)
        {
            if (_pending is not { } what)
            {
                return;
            }

            long start = Stopwatch.GetTimestamp();
            _dev.Enter();
            SleepWhileRunning();
            Synchronize(what);
            double waitMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            float ms = 0;
            if (_pendingTimed)
            {
                CudaApi.Check(CudaApi.cuEventElapsedTime(&ms, _start, _end), "cuEventElapsedTime");
            }

            _lastGpuMs = ms;
            _lastRunTimings = _pendingTimings with { GpuMs = ms, WaitMs = waitMs };
            if (_pendingPlacement is { } trial)
            {
                trial.Trial.Record(trial.Placement, ms);
                _pendingPlacement = null;
            }

            if (_scopePending.Value == this)
            {
                _scopePending.Value = null;
            }

            Volatile.Write(ref _pending, null);
        }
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
            int count;
            CudaApi.Check(CudaApi.cuMemcpyDtoHAsync(&count, _alloc[slot.Buffer].Pointer + (ulong)slot.ByteOffset, sizeof(int), _stream), "cuMemcpyDtoHAsync");
            Synchronize($"the count {symbol} of segment {Segment.Index}");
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

            long size = Math.Min(r.UsedBytes(bindings), _alloc[r.Buffer].Bytes - r.ByteOffset);
            ulong source = f.Source.Pointer + (ulong)(r.ByteOffset + f.SourceOffset);
            ulong target = _alloc[r.Buffer].Pointer + (ulong)r.ByteOffset;
            if (size > 0 && source != target)
            {
                CudaApi.Check(CudaApi.cuMemcpyDtoDAsync(target, source, (nuint)size, _stream), "cuMemcpyDtoDAsync");
            }
        }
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

    /// <summary>
    /// Keeps the recording cache bounded (data-dependent symbols can take a new value on every run) by evicting the recording that ran
    /// least recently: a serving decoder's decode steps, recorded first, stay while prompt-bearing shapes come and go.
    /// </summary>
    private void EvictOldestRecording()
    {
        if (_recorded.Count < MaxRecordings)
        {
            return;
        }

        string key = _lastExecuted.MinBy(p => p.Value).Key;
        _lastExecuted.Remove(key);
        _recorded.Remove(key);
        DestroyGraph(key);
        _placementTrials.Remove(key);
    }

    /// <summary>
    /// Runs a recorded step. With <see cref="DeviceFeatures.LaunchGraphs"/> a step recording that runs a second time is captured into
    /// a CUDA graph, and from then on replayed with one <c>cuGraphLaunch</c> instead of a host call per launch (decode steps repeat
    /// their recording: positions and lengths are runtime scalars uploaded before the launches). Steps that run once (prefill
    /// chunks of new lengths) are not captured, so they pay no instantiation.
    /// </summary>
    private void RunStep(CudaRecordedLaunch[] recording, string key, Bindings bindings, List<(Value Value, nint Staging, long Bytes)> downloads)
    {
        // A graph's scalar upload must read page-locked memory (a capture refuses pageable copies).
        bool scalarsCapturable = _program.ScalarSlots.Count == 0 || _runtimeSlotsPinned;
        if (!_dev.LaunchGraphs || DiagnosticSwitches.SyncEachLaunch || recording.Length < 2 || !scalarsCapturable)
        {
            Submit(recording, bindings, downloads, "the launches of segment " + Segment.Index);
            return;
        }

        _graphs.TryGetValue(key, out var entry);
        if (entry.Exec == 0 && entry.Runs >= 1 && !_uncaptured.Contains(key))
        {
            // The graph's driver memory is counted as the device's; when the device has no room for it, the step keeps running launch by
            // launch (a placement of many segments must not fail at its first capture).
            long bytes = CudaDevice.GraphBytes + recording.Length * CudaDevice.GraphBytesPerNode;
            if (_dev.TryChargeDriverMemory(bytes))
            {
                entry = Capture(recording, bindings, downloads, entry.Runs);
                if (entry.Exec != 0)
                {
                    _graphBytes[key] = bytes;
                }
                else
                {
                    _dev.ReleaseDriverMemory(bytes);
                    _uncaptured.Add(key);
                }
            }
            else
            {
                _uncaptured.Add(key);
            }
        }

        entry.Runs++;
        _graphs[key] = entry;
        if (entry.Exec == 0)
        {
            Submit(recording, bindings, downloads, "the launches of segment " + Segment.Index);
            return;
        }

        // The graph records the timing events itself (event record nodes around its launches).
        CudaApi.Check(CudaApi.cuGraphLaunch(entry.Exec, _stream), "cuGraphLaunch");
        _replayed = true;
        MarkPending("the graph of segment " + Segment.Index);
    }

    /// <summary>
    /// Launches a recording between the timing events, after its input copies and before its downloads, without waiting for it
    /// (<see cref="WaitForCompletion"/> does).
    /// </summary>
    private void Submit(ReadOnlySpan<CudaRecordedLaunch> launches, Bindings bindings, List<(Value Value, nint Staging, long Bytes)> downloads, string what)
    {
        QueueInputCopies(bindings);
        CudaApi.Check(CudaApi.cuEventRecord(_start, _stream), "cuEventRecord");
        _previousOneWave = false;   // copies may precede the first kernel: it is never a dependent
        foreach (var launch in launches)
        {
            Launch(launch);
        }

        CudaApi.Check(CudaApi.cuEventRecord(_end, _stream), "cuEventRecord");
        QueueDownloads(downloads);
        MarkPending(what);
    }

    /// <summary>
    /// Captures a step into an instantiated graph (or none, when the driver refuses the capture): its input copies, the launches of its
    /// recording and its downloads, with the timing events recorded around the launches, so a replay is one <c>cuGraphLaunch</c>. The
    /// copies read the page-locked scalar slots and staging buffers, and the other segments' output buffers, at the replay.
    /// </summary>
    private (int Runs, nint Graph, nint Exec) Capture(CudaRecordedLaunch[] recording, Bindings bindings, List<(Value Value, nint Staging, long Bytes)> downloads, int runs)
    {
        // The side streams are the device's, lent for the capture (a captured graph keeps its branches, not the streams); without them (no
        // device memory left for streams) the launches are captured one after another.
        var lanes = DiagnosticSwitches.ConcurrentLaunches ? _dev.TryRentLanes() : null;
        bool lanesReusable = false;
        try
        {
            var captured = Capture(recording, bindings, downloads, runs, lanes);
            lanesReusable = true;
            return captured;
        }
        finally
        {
            if (lanes is not null)
            {
                _dev.ReturnLanes(lanes, lanesReusable);
            }
        }
    }

    private (int Runs, nint Graph, nint Exec) Capture(CudaRecordedLaunch[] recording, Bindings bindings, List<(Value Value, nint Staging, long Bytes)> downloads, int runs,
        CudaConcurrentLanes? lanes)
    {
        CudaApi.Check(CudaApi.cuStreamBeginCapture(_stream, CudaApi.CaptureModeThreadLocal), "cuStreamBeginCapture");
        _previousOneWave = false;   // the graph's first kernel follows whatever the stream ran before it
        nint graph = 0;
        try
        {
            QueueInputCopies(bindings);
            CudaApi.Check(CudaApi.cuEventRecordWithFlags(_start, _stream, CudaApi.EventRecordExternal), "cuEventRecordWithFlags");
            _previousOneWave = false;
            if (lanes is not null && DiagnosticSwitches.GraphEdges && recording.Length <= MaxGraphEdgeLaunches && recording.All(l => l.Source is not null))
            {
                LaunchWithEdges(recording, lanes);
            }
            else if (lanes is not null)
            {
                LaunchBatches(recording, lanes);
            }
            else
            {
                foreach (var launch in recording)
                {
                    Launch(launch);
                }
            }

            CudaApi.Check(CudaApi.cuEventRecordWithFlags(_end, _stream, CudaApi.EventRecordExternal), "cuEventRecordWithFlags");
            QueueDownloads(downloads);
        }
        finally
        {
            CudaApi.Check(CudaApi.cuStreamEndCapture(_stream, &graph), "cuStreamEndCapture");
        }

        nint exec;
        if (CudaApi.cuGraphInstantiateWithFlags(&exec, graph, 0) != 0)
        {
            CudaApi.cuGraphDestroy(graph);
            return (runs, 0, 0);
        }

        if (DiagnosticSwitches.Trace)
        {
            Console.Error.WriteLine($"[cuda] segment {Segment.Index}: captured a graph of {recording.Length} launches");
        }

        return (runs, graph, exec);
    }

    private void DestroyGraph(string key)
    {
        _uncaptured.Remove(key);
        if (_graphs.Remove(key, out var entry) && entry.Exec != 0)
        {
            CudaApi.cuGraphExecDestroy(entry.Exec);
            CudaApi.cuGraphDestroy(entry.Graph);
        }

        if (_graphBytes.Remove(key, out long bytes))
        {
            _dev.ReleaseDriverMemory(bytes);
        }
    }

    /// <inheritdoc />
    public void ResetState()
    {
        try
        {
            ResetStateCore();
        }
        catch (CudaException e)
        {
            throw ExecutionFailure(e);
        }
    }

    /// <summary>The body of the public method of the same name without the <c>Core</c> suffix.</summary>
    private void ResetStateCore()
    {
        WaitForCompletion();
        _dev.Enter();
        RunLaunches(_program.ResetLaunches);
    }

    /// <inheritdoc/>
    public bool CanCopyStateRows => true;

    /// <inheritdoc/>
    /// <remarks>Device-to-device copies on the segment's stream, waited for (another segment's stream may read the state next).</remarks>
    public void CopyStateRows(IReadOnlyCollection<string> states, int from, int to, int count)
    {
        try
        {
            CopyStateRowsCore(states, from, to, count);
        }
        catch (CudaException e)
        {
            throw ExecutionFailure(e);
        }
    }

    /// <summary>The body of the public method of the same name without the <c>Core</c> suffix.</summary>
    private void CopyStateRowsCore(IReadOnlyCollection<string> states, int from, int to, int count)
    {
        var regions = StateRowCopies.Regions(_program, _borrowedStates, states, from, to, count, b => _alloc[b].Bytes);
        if (regions.Count == 0)
        {
            return;
        }

        WaitForCompletion();
        if (_scopePending.Value is { } other && other != this)
        {
            other.WaitForCompletion();   // the state may be another segment's (borrowed)
        }

        _dev.Enter();
        foreach (var (b, source, destination, bytes) in regions)
        {
            ulong pointer = _alloc[b].Pointer;
            CudaApi.Check(CudaApi.cuMemcpyDtoDAsync(pointer + (ulong)destination, pointer + (ulong)source, (nuint)bytes, _stream), "cuMemcpyDtoDAsync");
        }

        Synchronize("the state copies of segment " + Segment.Index);
    }

    private void RunLaunches(IReadOnlyList<KernelLaunch> launches)
    {
        if (launches.Count == 0)
        {
            return;
        }

        Run(Record(launches, new Bindings(new Dictionary<string, long>())));
    }

    /// <summary>Resolves the launches for <paramref name="bindings"/>: variant, kernel, packed arguments and grid, in program order.</summary>
    /// <param name="launches">The program's launches.</param>
    /// <param name="bindings">Symbol values.</param>
    /// <param name="launch">Also launch each recorded launch at once, after the start event (the caller records the end event).</param>
    private CudaRecordedLaunch[] Record(IReadOnlyList<KernelLaunch> launches, Bindings bindings, bool launch = false)
    {
        var recorded = new List<CudaRecordedLaunch>(launches.Count);
        if (launch)
        {
            CudaApi.Check(CudaApi.cuEventRecord(_start, _stream), "cuEventRecord");
            _previousOneWave = false;
        }

        // The order and hazard batches of the Vulkan recorder (independent launches moved into the same batch); a captured graph runs a
        // batch's launches side by side (LaunchBatches), everything else runs them in this order on one stream. Profiling keeps program order.
        bool reorder = DiagnosticSwitches.ConcurrentLaunches && !Profile;
        bool barrierPending = true;
        // The order cache holds the program's launch list only (other lists, such as state copies, are ordered afresh).
        var ordered = ReferenceEquals(launches, _program.Launches) ? HazardTracker.Order(launches, bindings, reorder, _orders, 0)
            : HazardTracker.Order(launches, bindings, reorder);
        foreach (var (item, _, variant, barrierBefore) in ordered)
        {
            barrierPending |= barrierBefore;
            var grid = variant.Grid(bindings);
            if (grid.X == 0 || grid.Y == 0 || grid.Z == 0)
            {
                continue;
            }

            var kernel = _dev.Kernel(variant.Kernel);
            if (kernel.Library is not null)
            {
                // Normally taken at construction; recordings come before any capture, so allocating here is safe.
                AcquireBlasWorkspace();
            }

            recorded.Add(new CudaRecordedLaunch(item.Name, ProfileName(item.Name, variant.Kernel.EntryPoint), kernel, grid.X, grid.Y, grid.Z,
                PackArguments(item, bindings, kernel.TensorMaps), barrierPending, item));
            barrierPending = false;
            if (launch)
            {
                Launch(recorded[^1]);
            }
        }

        return [.. recorded];
    }

    /// <summary>
    /// The kernel's parameter struct: every pointer (8 bytes) first, then the 32-bit scalars, as the kernels declare them, then the
    /// kernel's tensor maps (<paramref name="tensorMaps"/>, 128 bytes each from the next 64-byte boundary), encoded over the pointers
    /// they describe.
    /// </summary>
    private byte[] PackArguments(KernelLaunch launch, Bindings bindings, CudaTensorMapSpec[] tensorMaps)
    {
        int pointers = launch.Args.Count(a => a is PointerArg);
        int bytes = pointers * 8 + (launch.Args.Count - pointers) * 4;
        int mapsOffset = (bytes + 63) & ~63;
        if (tensorMaps.Length > 0)
        {
            bytes = mapsOffset + tensorMaps.Length * 128;
        }

        var packed = new byte[Math.Max(16, (bytes + 15) & ~15)];
        var addresses = new ulong[pointers];
        fixed (byte* p = packed)
        {
            int offset = 0;
            foreach (var arg in launch.Args)
            {
                if (arg is PointerArg pointer)
                {
                    addresses[offset / 8] = _alloc[pointer.Buffer].Pointer + (ulong)pointer.ByteOffset;
                    *(ulong*)(p + offset) = addresses[offset / 8];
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

            for (int m = 0; m < tensorMaps.Length; m++)
            {
                EncodeTensorMap(p + mapsOffset + m * 128, tensorMaps[m], addresses[tensorMaps[m].Pointer], launch.Name);
            }
        }

        return packed;
    }

    /// <summary>Encodes a tensor map of byte elements (boxes with 128-byte swizzled rows unless the spec says 64 or unswizzled) over <paramref name="address"/>.</summary>
    private static void EncodeTensorMap(byte* map, CudaTensorMapSpec spec, ulong address, string launch)
    {
        int rank = spec.Dims.Length;
        var dims = stackalloc ulong[rank];
        var strides = stackalloc ulong[Math.Max(1, rank - 1)];
        var box = stackalloc uint[rank];
        var elementStrides = stackalloc uint[rank];
        for (int d = 0; d < rank; d++)
        {
            dims[d] = spec.Dims[d];
            box[d] = spec.Box[d];
            elementStrides[d] = 1;
            if (d > 0)
            {
                strides[d - 1] = spec.Strides[d - 1];
            }
        }

        int result = CudaApi.cuTensorMapEncodeTiled(map, CudaApi.TensorMapUInt8, (uint)rank, address, dims, strides, box, elementStrides, 0,
            spec.Swizzle switch { 128 => CudaApi.TensorMapSwizzle128, 64 => CudaApi.TensorMapSwizzle64, _ => CudaApi.TensorMapSwizzleNone },
            CudaApi.TensorMapL2Promotion256, 0);
        if (result != 0)
        {
            throw new CudaException(result, $"Tensor map of {launch} (address 0x{address:x}, dims {string.Join(',', spec.Dims)}) could not be encoded: {CudaApi.ErrorText(result)}");
        }
    }

    /// <summary>Launches <paramref name="launches"/> on the segment's stream, waits for them and returns the GPU time in ms.</summary>
    private double Run(ReadOnlySpan<CudaRecordedLaunch> launches)
    {
        CudaApi.Check(CudaApi.cuEventRecord(_start, _stream), "cuEventRecord");
        _previousOneWave = false;   // copies may precede the first kernel: it is never a dependent
        foreach (var launch in launches)
        {
            Launch(launch);
        }

        CudaApi.Check(CudaApi.cuEventRecord(_end, _stream), "cuEventRecord");
        Synchronize("the launches of segment " + Segment.Index);
        float ms;
        CudaApi.Check(CudaApi.cuEventElapsedTime(&ms, _start, _end), "cuEventElapsedTime");
        return ms;
    }

    /// <summary>
    /// Launches a recording inside a stream capture, its hazard batches one after another and the launches of a batch side by side: the
    /// first on the segment's stream, the others on the side lanes forked from it and joined back before the next batch. Launches of a
    /// batch of several are never programmatic dependents (their stream predecessor is not their producer); a single-launch batch keeps
    /// the dependent launch where the previous batch was one launch too. The library GEMMs of a batch share one stream
    /// (<see cref="BatchLanes"/>): they all use the scope's one cuBLASLt workspace.
    /// </summary>
    private void LaunchBatches(CudaRecordedLaunch[] recording, CudaConcurrentLanes lanes)
    {
        var library = new List<bool>();
        for (int begin = 0; begin < recording.Length;)
        {
            int end = begin + 1;
            while (end < recording.Length && !recording[end].BarrierBefore)
            {
                end++;
            }

            if (end - begin == 1)
            {
                Launch(recording[begin]);
                begin = end;
                continue;
            }

            library.Clear();
            for (int i = begin; i < end; i++)
            {
                library.Add(recording[i].Kernel.Library is not null);
            }

            int[] lane = BatchLanes(library);
            lanes.Fork(_stream);
            _previousOneWave = false;
            for (int i = begin; i < end; i++)
            {
                _previousOneWave = false;
                Launch(recording[i], lane[i - begin] < 0 ? _stream : lanes.Stream(lane[i - begin]));
            }

            lanes.Join(_stream);
            _previousOneWave = false;
            begin = end;
        }
    }

    /// <summary>
    /// The stream of each launch of a barrier batch in <see cref="LaunchBatches"/>: -1 for the segment's stream, else the side-launch
    /// index passed to <see cref="CudaConcurrentLanes.Stream"/>. The first launch runs on the segment's stream, the others take the next
    /// side indices, except that every library GEMM (<paramref name="library"/>) after the batch's first one runs on that one's stream:
    /// cuBLASLt's workspace (<see cref="_blasWorkspace"/>, one per sharing scope) must not be used by two GEMMs at once, and their writes do not list it,
    /// so the hazard batches may hold several (the two products of a gate / up pair, q / k / v) (#606).
    /// </summary>
    /// <param name="library">Per launch of the batch, in recording order: whether it is a library GEMM.</param>
    internal static int[] BatchLanes(IReadOnlyList<bool> library)
    {
        var lane = new int[library.Count];
        int next = 0;
        int? libraryLane = null;
        for (int i = 0; i < library.Count; i++)
        {
            if (library[i] && libraryLane is { } shared)
            {
                lane[i] = shared;
                continue;
            }

            lane[i] = i == 0 ? -1 : next++;
            if (library[i])
            {
                libraryLane = lane[i];
            }
        }

        return lane;
    }

    /// <summary>
    /// Most launches a captured graph orders by their conflicts (<see cref="LaunchWithEdges"/>); the edges' search keeps a bit set of
    /// ancestors per launch (quadratic), so longer recordings keep the barrier batches.
    /// </summary>
    private const int MaxGraphEdgeLaunches = 8192;

    /// <summary>
    /// Launches a recording inside a stream capture so that each launch waits only for the launches it conflicts with
    /// (<see cref="HazardTracker.Dependencies"/>), not for every launch of the previous barrier batch (#603): the segment's stream and the
    /// side lanes carry chains, a launch goes on the stream whose last launch it depends on (the latest such), else on the stream idle
    /// longest, and waits for its dependencies on other streams through <see cref="CudaConcurrentLanes.Edge"/> events. Library GEMMs share
    /// one workspace, so each also waits for the previous one. A launch stays a programmatic dependent only where it follows its sole
    /// dependency (or an unrelated launch) on the same stream with no other wait, as a single-launch batch after another would.
    /// </summary>
    private void LaunchWithEdges(CudaRecordedLaunch[] recording, CudaConcurrentLanes lanes)
    {
        int n = recording.Length;
        var dependencies = HazardTracker.Dependencies([.. recording.Select(l => l.Source!)]);
        const int streams = CudaConcurrentLanes.LaneCount + 1;
        var tail = new int[streams];
        Array.Fill(tail, -1);
        // known[s * streams + t]: the latest launch of stream t that stream s has waited for (it then follows everything before it on t too).
        var known = new int[streams * streams];
        Array.Fill(known, -1);
        var streamOf = new int[n];
        var waits = new List<int>[n];
        var edgeSlot = new int[n];
        Array.Fill(edgeSlot, -1);
        var dependent = new bool[n];
        int slots = 0;
        int lastLibrary = -1;
        int previous = -1;   // the latest launch that is not detached
        for (int j = 0; j < n; j++)
        {
            var deps = dependencies[j];
            if (recording[j].Source!.Detached)
            {
                // Its own lane, waiting for what it starts after; no stream's tail changes, so no launch queues behind it. Without the
                // launch it starts after (not recorded for these bindings) it would start with the step: it is left out.
                streamOf[j] = deps.Length == 0 ? SkippedDetached : Detached;
                foreach (int d in deps)
                {
                    (waits[j] ??= []).Add(d);
                    if (edgeSlot[d] < 0)
                    {
                        edgeSlot[d] = slots++;
                    }
                }

                continue;
            }

            if (recording[j].Kernel.Library is not null)
            {
                if (lastLibrary >= 0 && !deps.Contains(lastLibrary))
                {
                    deps = [.. deps, lastLibrary];
                }

                lastLibrary = j;
            }

            int chosen = -1;
            foreach (int d in deps)
            {
                if (tail[streamOf[d]] == d && (chosen < 0 || d > tail[chosen]))
                {
                    chosen = streamOf[d];
                }
            }

            if (chosen < 0)
            {
                chosen = 0;
                for (int s = 1; s < streams; s++)
                {
                    if (tail[s] < tail[chosen])
                    {
                        chosen = s;
                    }
                }
            }

            foreach (int d in deps)
            {
                int from = streamOf[d];
                if (from == chosen || known[chosen * streams + from] >= d)
                {
                    continue;
                }

                (waits[j] ??= []).Add(d);
                known[chosen * streams + from] = d;
                if (edgeSlot[d] < 0)
                {
                    edgeSlot[d] = slots++;
                }
            }

            dependent[j] = previous >= 0 && waits[j] is null && streamOf[previous] == chosen && tail[chosen] == previous && deps.All(d => d == previous);
            streamOf[j] = chosen;
            tail[chosen] = j;
            previous = j;
        }

        lanes.Fork(_stream);
        for (int j = 0; j < n; j++)
        {
            if (streamOf[j] == SkippedDetached)
            {
                continue;
            }

            if (streamOf[j] == Detached)
            {
                nint side = lanes.DetachedStream();
                foreach (int d in waits[j] ?? [])
                {
                    CudaApi.Check(CudaApi.cuStreamWaitEvent(side, lanes.Edge(edgeSlot[d]), 0), "cuStreamWaitEvent");
                }

                LaunchDetached(recording[j], side);
                continue;
            }

            nint stream = streamOf[j] == 0 ? _stream : lanes.Stream(streamOf[j] - 1);
            if (waits[j] is { } list)
            {
                foreach (int d in list)
                {
                    CudaApi.Check(CudaApi.cuStreamWaitEvent(stream, lanes.Edge(edgeSlot[d]), 0), "cuStreamWaitEvent");
                }
            }

            if (!dependent[j])
            {
                _previousOneWave = false;
            }

            Launch(recording[j], stream);
            if (edgeSlot[j] >= 0)
            {
                CudaApi.Check(CudaApi.cuEventRecord(lanes.Edge(edgeSlot[j]), stream), "cuEventRecord");
            }
        }

        lanes.Join(_stream);
        _previousOneWave = false;
    }

    private void Launch(CudaRecordedLaunch launch) => Launch(launch, _stream);

    /// <summary><c>streamOf</c> in <see cref="LaunchWithEdges"/> of a detached launch (the lanes' detached stream).</summary>
    private const int Detached = -1;

    /// <summary><c>streamOf</c> in <see cref="LaunchWithEdges"/> of a detached launch left out (the launch it starts after did not run).</summary>
    private const int SkippedDetached = -2;

    /// <summary>
    /// Launches a detached launch (<see cref="KernelLaunch.Detached"/>: an L2 weight prefetch, #568) on <paramref name="stream"/>, never as a
    /// programmatic dependent; the state that decides the next launch's dependent form describes the segment's own streams, so it is kept.
    /// </summary>
    private void LaunchDetached(CudaRecordedLaunch launch, nint stream)
    {
        (bool oneWave, long shared, long blocks) = (_previousOneWave, _previousShared, _previousBlocks);
        _previousOneWave = false;
        _launchingDetached = true;
        try
        {
            Launch(launch, stream);
        }
        finally
        {
            _launchingDetached = false;
            (_previousOneWave, _previousShared, _previousBlocks) = (oneWave, shared, blocks);
        }
    }

    /// <summary>Set while <see cref="LaunchDetached"/> runs: every other path skips detached launches (a join or stream order would make later launches wait for them).</summary>
    private bool _launchingDetached;

    private void Launch(CudaRecordedLaunch launch, nint stream)
    {
        if (launch.Source is { Detached: true } && !_launchingDetached)
        {
            return;
        }

        var kernel = launch.Kernel;
        if (kernel.Library is { } gemm)
        {
            // Library GEMM: arguments x, w, y (device addresses), then the row count.
            var args = launch.Arguments;
            _previousOneWave = false;
            _dev.Blas!.Gemm(stream, gemm.Type, gemm.N, gemm.K, BitConverter.ToUInt32(args, 24),
                BitConverter.ToUInt64(args, 0), BitConverter.ToUInt64(args, 8), BitConverter.ToUInt64(args, 16), _blasWorkspace!.Buffer.Pointer);
            if (DiagnosticSwitches.SyncEachLaunch)
            {
                Synchronize(launch.Name);
            }

            return;
        }

        fixed (byte* arguments = launch.Arguments)
        {
            void* parameter = arguments;
            long blocks = (long)launch.GridX * launch.GridY * launch.GridZ;
            bool oneWave = kernel.ResidentBlocks > 0 && blocks <= kernel.ResidentBlocks;
            int sms = _dev.Properties.Multiprocessors;
            bool dependent = kernel.WaitsForPrevious && _dev.DependentLaunches && _previousOneWave
                             && (oneWave || (kernel.HasIndependentPrologue && DiagnosticSwitches.MultiWaveDependents))
                             && (kernel.HasIndependentPrologue || _previousBlocks + blocks <= sms
                                 || kernel.SharedPerBlock * ((blocks + sms - 1) / sms) <= Math.Max(_previousShared, DependentSharedFloor));
            _previousOneWave = oneWave;
            _previousShared = kernel.SharedPerBlock * kernel.BlocksPerMultiprocessor;
            _previousBlocks = blocks;
            int result = dependent
                ? LaunchDependent(kernel, launch, &parameter, stream)
                : CudaApi.cuLaunchKernel(kernel.Function, launch.GridX, launch.GridY, launch.GridZ, kernel.ThreadsX, kernel.ThreadsY, kernel.ThreadsZ,
                    (uint)kernel.SharedBytes, stream, &parameter, null);
            if (result != 0)
            {
                throw CudaApi.Failure(result, $"CUDA launch of {launch.Name} (grid {launch.GridX}x{launch.GridY}x{launch.GridZ}) failed: {CudaApi.ErrorText(result)}", _dev);
            }
        }

        if (DiagnosticSwitches.SyncEachLaunch)
        {
            Synchronize(launch.Name);
        }
    }

    /// <summary>
    /// Launches <paramref name="kernel"/> as a programmatic dependent of the previous launch in the stream (<see cref="CudaDevice.DependentLaunches"/>):
    /// it may start while that launch's last blocks run and waits for it at its entry. A driver without <c>cuLaunchKernelEx</c> switches
    /// the device back to plain launches.
    /// </summary>
    private int LaunchDependent(CudaKernel kernel, CudaRecordedLaunch launch, void** parameter, nint stream)
    {
        var attribute = new CuLaunchAttribute { Id = CudaApi.LaunchAttributeProgrammaticStreamSerialization, Value = 1 };
        var config = new CuLaunchConfig
        {
            GridX = launch.GridX,
            GridY = launch.GridY,
            GridZ = launch.GridZ,
            BlockX = kernel.ThreadsX,
            BlockY = kernel.ThreadsY,
            BlockZ = kernel.ThreadsZ,
            SharedMemoryBytes = (uint)kernel.SharedBytes,
            Stream = stream,
            Attributes = &attribute,
            AttributeCount = 1,
        };
        try
        {
            return CudaApi.cuLaunchKernelEx(&config, kernel.Function, parameter, null);
        }
        catch (EntryPointNotFoundException)
        {
            _dev.DependentLaunches = false;
            return CudaApi.cuLaunchKernel(kernel.Function, launch.GridX, launch.GridY, launch.GridZ, kernel.ThreadsX, kernel.ThreadsY, kernel.ThreadsZ,
                (uint)kernel.SharedBytes, stream, parameter, null);
        }
    }

    private void Synchronize(string what)
    {
        int result = CudaApi.cuStreamSynchronize(_stream);
        if (result != 0)
        {
            throw CudaApi.Failure(result, $"CUDA execution of {what} failed: {CudaApi.ErrorText(result)}", _dev);
        }
    }

    /// <summary>
    /// The launch name as profiles show it: without the node name (its second word), with the kernel's entry point, so launches of
    /// the same kind add up as in the Vulkan provider's profile.
    /// </summary>
    private static string ProfileName(string name, string entryPoint)
    {
        var parts = name.Split(' ');
        return $"{parts[0]}{(parts.Length > 2 ? " " + string.Join(" ", parts[2..]) : "")} {entryPoint}";
    }

    /// <summary>
    /// Runs the recording once for the profile and accumulates each launch's GPU time in <see cref="ProfileData"/>: queued behind a stream
    /// gate with a timer stamp between every two launches (<see cref="CudaQueuedProfile"/>, #1721), so the launches run back to back as in an
    /// unprofiled execution (without the programmatic dependent launches and concurrent graph branches of one), or with <c>SHARPLIGHT_CUDA_PROFILE_ISOLATED=1</c> (or where the gate is unavailable) each between its own pair
    /// of events with a wait after it (the profile before #1721: every launch then also pays launch latency and the idle device's ramp-up; also
    /// with <c>SHARPLIGHT_CUDA_SYNC</c>, whose waits would never end on a held stream).
    /// </summary>
    private void RunProfiled(CudaRecordedLaunch[] launches, string key)
    {
        if (!DiagnosticSwitches.ProfileIsolated && !_queuedProfileTried)
        {
            _queuedProfileTried = true;
            _queuedProfile = CudaQueuedProfile.TryCreate(_dev, _stream);
        }

        var times = new double[launches.Length];
        if (_queuedProfile is { } profile && !DiagnosticSwitches.ProfileIsolated && !DiagnosticSwitches.SyncEachLaunch)
        {
            RunQueued(launches, profile, times);
        }
        else
        {
            for (int i = 0; i < launches.Length; i++)
            {
                times[i] = Run(new ReadOnlySpan<CudaRecordedLaunch>(in launches[i]));
            }
        }

        double total = 0;
        for (int i = 0; i < launches.Length; i++)
        {
            double ms = times[i];
            total += ms;
            string name = $"{launches[i].ProfileName} {key}";
            ProfileData[name] = ProfileData.TryGetValue(name, out var entry)
                ? (entry.Ms + ms, entry.Count + 1, Math.Min(entry.MinMs, ms))
                : (ms, 1, ms);
        }

        LastGpuMs = total;
    }

    /// <summary>
    /// The queued profile of <see cref="RunProfiled"/>: chunks of at most <see cref="CudaQueuedProfile.MaxLaunches"/> launches, each queued
    /// on the held stream with a stamp kernel after every launch, then released and waited for. Launches stay plain (never programmatic
    /// dependents: a dependent would start before the stamp after its predecessor) and in program order.
    /// </summary>
    private void RunQueued(CudaRecordedLaunch[] launches, CudaQueuedProfile profile, double[] times)
    {
        for (int begin = 0; begin < launches.Length; begin += CudaQueuedProfile.MaxLaunches)
        {
            int count = Math.Min(CudaQueuedProfile.MaxLaunches, launches.Length - begin);
            profile.Hold(_stream);
            try
            {
                for (int i = 0; i < count; i++)
                {
                    _previousOneWave = false;
                    Launch(launches[begin + i]);
                    profile.Stamp(_stream);
                }
            }
            finally
            {
                profile.Release();
            }

            profile.Download(_stream);
            Synchronize("the launches of segment " + Segment.Index);
            profile.Elapsed(times.AsSpan(begin, count));
        }
    }

    /// <summary>The gate and stamps of the queued profile (#1721), created at the first profiled run; null where the device has none.</summary>
    private CudaQueuedProfile? _queuedProfile;
    private bool _queuedProfileTried;

    /// <summary>Number of launches of a step with the given token count (all on one stream, so no barriers).</summary>
    /// <param name="tokens">Value of every symbol.</param>
    public (int Dispatches, int Barriers) Stats(long tokens)
    {
        var bindings = new Bindings(_program.Symbols.ToDictionary(s => s, _ => tokens));
        return (HazardTracker.Order(_program.Launches, bindings, reorder: false).Count, 0);
    }

    /// <summary>The public members' wait for the pending execution: <see cref="WaitForCompletion"/> with CUDA failures as <see cref="DeviceExecutionException"/>.</summary>
    private void WaitForExecution()
    {
        try
        {
            WaitForCompletion();
        }
        catch (CudaException e)
        {
            throw ExecutionFailure(e);
        }
    }

    /// <summary>
    /// A failed CUDA call of this segment's work as the provider-neutral <see cref="DeviceExecutionException"/> (the driver's code stays in
    /// the internal <see cref="CudaException"/> inside); device losses are already <see cref="DeviceLostException"/>s.
    /// </summary>
    /// <param name="error">The failed call.</param>
    private DeviceExecutionException ExecutionFailure(CudaException error) => new(_dev.Info.Name, error.Message, error);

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
            try
            {
                WaitForCompletion();
            }
            catch (Exception e) when (e is CudaException or DeviceLostException)
            {
                // The failure was the execution's; the buffers are freed regardless.
            }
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
            catch (Exception e) when (e is CudaException or DeviceLostException)
            {
                // The sums since the last flush are lost with the failed execution.
            }
            finally
            {
                _inputStatistics.Dispose();
            }
        }

        // A device whose primary context was reset after a loss (CudaDevice.ContextReset) took these events with it.
        if (_streamDone != 0 && !_dev.IsDisposed)
        {
            // Copies queued by BeginStreaming without an execution may still be running.
            CudaApi.cuEventSynchronize(_streamDone);
            CudaApi.cuEventDestroy(_streamDone);
        }

        if (_diskCopyDone != 0 && !_dev.IsDisposed)
        {
            CudaApi.cuEventDestroy(_diskCopyDone);
        }

        foreach (var (_, start, _) in _registeredWeights.Where(r => r.Bytes > 0))
        {
            _dev.UnregisterHost((byte*)start);
        }

        _recorded.Clear();
        _lastExecuted.Clear();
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

        _blasWorkspace?.Release();
        _blasWorkspace = null;
        _leases.Clear();
        _alloc.Clear();
        if (_dev.IsDisposed)
        {
            return;
        }

        _dev.Enter();
        foreach (string key in _graphs.Keys.ToList())
        {
            DestroyGraph(key);
        }

        if (_runtimeSlots != null)
        {
            _dev.FreeHost((byte*)_runtimeSlots, RuntimeSlots * sizeof(uint), _runtimeSlotsPinned);
        }

        _staging?.Dispose();
        _queuedProfile?.Dispose();

        if (_start != 0)
        {
            CudaApi.cuEventDestroy(_start);
        }

        if (_end != 0)
        {
            CudaApi.cuEventDestroy(_end);
        }

        if (_stream != 0)
        {
            _dev.DestroyStream(_stream);
        }

        if (_streamCharged)
        {
            _dev.ReleaseDriverMemory(CudaDevice.StreamBytes);
        }
    }
}
