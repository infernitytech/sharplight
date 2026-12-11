using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Text;
using Sharplight.Cuda.Interop;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;

namespace Sharplight.Cuda;

/// <summary>An opened CUDA device: the GPU's primary context, its loaded kernels and device memory.</summary>
internal sealed unsafe class CudaDevice : IComputeDevice
{
    /// <summary>Prefix of the device stage's cache keys (<c>cubin/&lt;kernel content hash&gt;</c>).</summary>
    internal const string CubinKeyPrefix = "cubin/";

    /// <summary>Artifact kind of the device stage.</summary>
    internal const string CubinKind = "cubin";

    /// <summary>Version of the kernel argument layout, part of the device stage's identity.</summary>
    private const string KernelAbiVersion = CudaCodeGenerator.KernelAbiVersion;

    /// <summary>Bytes of the driver linker's error log.</summary>
    private const int LinkLogBytes = 16384;

    private readonly ConcurrentDictionary<string, Lazy<CudaKernel>> _kernels = new();
    /// <summary>Records compilations that come without a model-level cache (graphs built in code) into the artifact store.</summary>
    private readonly CompilationArtifacts _ownArtifacts = new();
    private readonly bool _kernelBinaries;
    private readonly long _budget;
    private readonly nint _context;
    private readonly Lazy<CudaBlas?> _blas;
    private long _used;
    private long _pinnedUsed;
    /// <summary>Serializes the driver calls whose device memory <see cref="ReusableDriverBytes"/> measures with the allocations and frees of buffers.</summary>
    private readonly Lock _driverMemoryLock = new();
    /// <summary>Device memory the loaded kernels' modules took (<see cref="ReusableDriverBytes"/>).</summary>
    private long _moduleBytes;
    /// <summary>Device memory the cuBLASLt handle took when it was created (<see cref="ReusableDriverBytes"/>).</summary>
    private long _libraryBytes;
    /// <summary>Device memory the driver took for the segments' streams, which it keeps in a pool after they are destroyed (<see cref="ReusableDriverBytes"/>).</summary>
    private long _streamPoolBytes;
    /// <summary>Segment streams that exist now, and the most that existed at once (<see cref="CreateStream"/>).</summary>
    private int _liveStreams;
    private int _peakStreams;
    private bool _disposed;
    /// <summary>Side streams lent to graph captures (<see cref="TryRentLanes"/>): one set per capture running at the time, not one per segment.</summary>
    private readonly ConcurrentBag<CudaConcurrentLanes> _lanes = [];

    /// <summary>Kernels whose cubin came from the device stage or the artifact store (diagnostics, tests).</summary>
    internal int CubinsFromCache;

    /// <summary>Kernels loaded from the architecture's cubins (<c>cubin-arch/*</c>, compiled by NVRTC without a device; diagnostics, tests).</summary>
    internal int ArchCubinsLoaded;

    /// <summary>Architecture cubins the driver rejected, whose kernels were linked from PTX instead (diagnostics, tests).</summary>
    internal int ArchCubinsRejected;

    /// <summary>Kernels linked from PTX by the driver in this process (diagnostics, tests).</summary>
    internal int CubinsLinked;

    /// <summary>Summed time of loading kernels (linking and module loads).</summary>
    internal long KernelLoadTicks;

    /// <summary>Kernel modules loaded (library kernels not included).</summary>
    internal int ModulesLoaded;

    /// <summary>Kernels the device's compilations needed, and of those the ones whose portable code came from a cache (<see cref="CodeStatistics"/>).</summary>
    private long _kernelsNeeded, _kernelsFromCache;

    /// <inheritdoc/>
    public DeviceCodeStatistics CodeStatistics => new(Interlocked.Read(ref _kernelsNeeded), Interlocked.Read(ref _kernelsFromCache), Volatile.Read(ref ModulesLoaded),
        Volatile.Read(ref CubinsFromCache) + Volatile.Read(ref ArchCubinsLoaded), Volatile.Read(ref ArchCubinsRejected),
        TimeSpan.FromSeconds((double)Interlocked.Read(ref KernelLoadTicks) / Stopwatch.Frequency));

    internal CudaDevice(CudaDeviceProperties properties, DeviceInfo info, DeviceOptions options)
    {
        Properties = properties;
        Info = info;
        Options = options;
        EnabledFeatures = DeviceFeatures.Effective(info.Features, options.DisabledFeatures);
        ArtifactStore = ArtifactStore.For(options);
        Code = new CudaCodeGenerator(properties.ComputeCapability, properties.KernelSharedMemory, EnabledFeatures,
            options.ResolveSubmissionBudgetMs(info.SubmissionBudgetMs),
            options.ResolveConcurrentWorkgroups(info.ConcurrentWorkgroups), properties.Multiprocessors, storage: options.Storage);
        _kernelBinaries = !DeviceFeatures.DisabledByEnvironment.Contains(DeviceFeatures.KernelBinaries) && !options.DisabledFeatures.Contains(DeviceFeatures.KernelBinaries);
        LaunchGraphs = !DeviceFeatures.DisabledByEnvironment.Contains(DeviceFeatures.LaunchGraphs) && !options.DisabledFeatures.Contains(DeviceFeatures.LaunchGraphs);
        BatchesCopies = properties.DriverVersion >= CudaApi.BatchCopyDriverVersion;
        DependentLaunches = properties.ComputeCapability >= NvrtcTranslator.DependentLaunchCapability
                            && !DeviceFeatures.DisabledByEnvironment.Contains(DeviceFeatures.DependentLaunches) && !options.DisabledFeatures.Contains(DeviceFeatures.DependentLaunches);
        ArtifactTargets = _kernelBinaries
            ? [Code.CreateCodeTarget(info.Provider), CreateCubinTarget(), CudaCodeGenerator.CreateArchCubinTarget(info.Provider, properties.ComputeCapability, null)]
            : [Code.CreateCodeTarget(info.Provider)];
        Limits = DeviceMemoryLimits.For(options);
        _budget = options.MemoryBudget ?? DeviceMemoryLimits.Apply(info.TotalMemory, Limits.DeviceMemory);
        _blas = new Lazy<CudaBlas?>(() =>
        {
            Enter();
            CudaBlas? blas = null;
            _libraryBytes = MeasureDriverMemory(() => blas = CudaBlas.TryCreate(this), MaxLibraryBytes);
            return blas;
        });
        (_context, Stream, _resetGeneration) = OpenPrimaryContext(properties.Ordinal, info);
    }

    /// <summary>
    /// Primary context resets per CUDA ordinal (<see cref="OpenPrimaryContext"/>). A device opened before the last reset of its ordinal holds
    /// handles (streams, modules, memory, events, graphs) of a context that no longer exists: <see cref="ContextReset"/>.
    /// </summary>
    private static readonly ConcurrentDictionary<int, int> s_contextResets = new();

    private static readonly Lock s_resetLock = new();

    /// <summary>The value of <see cref="s_contextResets"/> for this device's ordinal when it was opened.</summary>
    private readonly int _resetGeneration;

    /// <summary>
    /// Retains the primary context and creates the upload stream in it. The primary context is shared per process and keeps a sticky error
    /// (<see cref="CudaApi.LeavesContextUnusable"/>) until it is reset, so a device reopened after a loss (<see cref="DevicePool.Retire"/>)
    /// resets it and retains it again (the reset destroys the old context's handle: a later <c>cuCtxSetCurrent</c> of it fails with
    /// CUDA_ERROR_CONTEXT_IS_DESTROYED). The devices opened before (<see cref="ContextReset"/>) then hold nothing usable any more: they report
    /// the loss on use and skip their handles when they are disposed.
    /// <para>
    /// On a real GPU (RTX PRO 6000, driver 610.57 / CUDA 13.3; #690) the reset does not bring the GPU back: after an illegal address (700) or
    /// a trap (719) every <c>cuDevicePrimaryCtxRetain</c> and <c>cuCtxCreate</c> of the process returns the sticky code again, with every retain
    /// released and after the reset, as NVIDIA documents for these errors ("the process must be terminated and relaunched"). The open then
    /// fails with <see cref="DeviceLostException"/> saying so (<see cref="DeviceLostException.RequiresRestart"/>, #744); a driver that does
    /// recover gets the fresh context.
    /// </para>
    /// </summary>
    private static (nint Context, nint Stream, int Generation) OpenPrimaryContext(int ordinal, DeviceInfo info)
    {
        lock (s_resetLock)
        {
            bool reset = false;
            while (true)
            {
                nint context;
                int failed = CudaApi.cuDevicePrimaryCtxRetain(&context, ordinal);
                string call = "cuDevicePrimaryCtxRetain";
                if (failed == 0)
                {
                    nint stream = 0;
                    call = "cuCtxSetCurrent";
                    failed = CudaApi.cuCtxSetCurrent(context);
                    if (failed == 0)
                    {
                        call = "cuStreamCreate";
                        failed = CudaApi.cuStreamCreate(&stream, CudaApi.StreamNonBlocking);
                    }

                    if (failed == 0)
                    {
                        return (context, stream, s_contextResets.GetValueOrDefault(ordinal));
                    }

                    CudaApi.cuDevicePrimaryCtxRelease(ordinal);
                }

                if (!CudaApi.LeavesContextUnusable(failed))
                {
                    CudaApi.Check(failed, call);
                }

                if (reset)
                {
                    string message = $"CUDA {call} failed: {CudaApi.ErrorText(failed)}";
                    throw new DeviceLostException(info,
                        $"{message}. The driver keeps this error for the whole process, also after a primary context reset: restart the process to use the GPU again.",
                        new CudaException(failed, message))
                    {
                        RequiresRestart = true,
                    };
                }

                CudaApi.Check(CudaApi.cuDevicePrimaryCtxReset(ordinal), "cuDevicePrimaryCtxReset");
                s_contextResets.AddOrUpdate(ordinal, 1, static (_, generation) => generation + 1);
                reset = true;
            }
        }
    }

    /// <summary>
    /// True once a device opened after a loss reset the primary context this device was opened in (<see cref="OpenPrimaryContext"/>): its
    /// context, memory and driver objects are gone, so it reports <see cref="DeviceLostException"/> on use and frees nothing on dispose.
    /// </summary>
    internal bool ContextReset => s_contextResets.GetValueOrDefault(Properties.Ordinal) != _resetGeneration;

    internal CudaDeviceProperties Properties { get; }

    /// <summary>
    /// The caps of <see cref="DeviceOptions.MemoryLimits"/> and the environment that apply to this device: the device memory cap fails
    /// allocations beyond it, the pinned host memory cap bounds page-locked staging (0: pageable copies). CUDA has no BAR window to
    /// cap and no per-allocation limit of its own; <see cref="DeviceMemoryLimits.MaxAllocation"/> bounds staging buffers and the weight
    /// buffers (<see cref="LargestWeightBuffer"/>: larger weights are split into row ranges, as on devices with such a limit).
    /// </summary>
    internal DeviceMemoryLimits Limits { get; }

    /// <summary>The stream of uploads and buffer initialization (each segment executes on a stream of its own).</summary>
    internal nint Stream { get; }

    /// <summary>Lowering and PTX generation for this device.</summary>
    internal CudaCodeGenerator Code { get; }

    public DeviceInfo Info { get; }

    public DeviceOptions Options { get; }

    /// <summary>Detected features minus the ones disabled for this device.</summary>
    public IReadOnlySet<string> EnabledFeatures { get; }

    /// <summary>
    /// Code tier: PTX kernels (<c>kernel/*</c>), content addressed. Binary tier (unless <see cref="DeviceFeatures.KernelBinaries"/> is
    /// disabled): a cubin per kernel (<c>cubin/*</c>), matched on GPU name, CUDA driver version and kernel ABI, and the architecture's
    /// cubins NVRTC compiled without a device (<c>cubin-arch/*</c>), matched on the compute capability and kernel ABI. Loads prefer the
    /// driver's cubin, then the architecture's, then link the PTX.
    /// </summary>
    public IReadOnlyList<ArtifactTarget> ArtifactTargets { get; }

    public ArtifactStore? ArtifactStore { get; }

    /// <inheritdoc />
    /// <remarks><see cref="DeviceMemoryInfo.PlanningAvailable"/>: on an integrated device it counts the host's reclaimable memory (#2869).</remarks>
    public long AvailableMemory => GetMemoryInfo().PlanningAvailable;

    /// <inheritdoc />
    public bool SharesWeights => true;

    /// <inheritdoc />
    public bool StreamsWeights => true;

    /// <inheritdoc />
    public int SharedSegmentIoCopies => 1;

    /// <inheritdoc />
    public bool StreamsSelectedExperts => true;

    /// <inheritdoc />
    /// <remarks>The lowering's own rule (<c>GraphLowerer.ResidentWeightBytes</c>): NVFP4_GS weights taking the planar repack hold its smaller size.</remarks>
    public long ResidentWeightBytes(WeightInfo weight, IReadOnlyList<Node> readers, CompileOptions options)
        => GraphLowerer.ResidentWeightBytes(weight, readers, options.FeaturesFor(this), Code.MaxSharedMemory, Code.Compiler.CompilesCuda(ShaderTarget.Ptx), options);

    /// <inheritdoc />
    /// <remarks>
    /// CUDA has no per-allocation limit: <see cref="DeviceMemoryLimits.MaxAllocation"/> when one is set (it emulates such a device, e.g. to
    /// test split weights, #1009), else no limit.
    /// </remarks>
    public long LargestWeightBuffer => Limits.MaxAllocation ?? long.MaxValue;

    /// <inheritdoc/>
    public bool StreamsFromExpertCache => true;

    /// <summary>The submission budget in ms (0 = unlimited).</summary>
    public double SubmissionBudgetMs => Code.SubmissionBudgetMs;

    /// <summary>
    /// True once the device was disposed or its primary context was reset after a loss (<see cref="ContextReset"/>): its context and memory
    /// are gone, so the owners of its buffers and driver objects skip them.
    /// </summary>
    internal bool IsDisposed => _disposed || ContextReset;

    /// <summary>Makes the device's context current on the calling thread (every driver call needs it).</summary>
    internal void Enter()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (ContextReset)
        {
            // The handle may name the new context by now: never make it current for this device's stale objects.
            throw new DeviceLostException(this, "The CUDA primary context was reset after a device loss; reload the model on a new device.");
        }

        CudaApi.Current = this;
        CudaApi.Check(CudaApi.cuCtxSetCurrent(_context), "cuCtxSetCurrent");
    }

    /// <summary>
    /// Free and total memory of the GPU as the driver reports it (every process), the device's own allocations as ours. A configured
    /// budget or device memory cap bounds what this device may hold, so what is still available is the smaller of the driver's free
    /// memory and the cap minus our own use.
    /// </summary>
    /// <remarks>
    /// The driver memory the device keeps for reuse (<see cref="ReusableDriverBytes"/>: loaded kernels, the streams' pool) counts as available:
    /// the next compilation takes it from there rather than from free memory. Without it a model's first compilation saw that memory free and
    /// every later one did not, so a placement at the edge put a layer's experts on the GPU the first time and on the CPU fallback after that
    /// (Mistral Small 4 119B Q4_K_M on 32 GB: 56 MiB, 53 against 52 GPU groups, #1422).
    /// </remarks>
    /// <remarks>
    /// On an integrated device (<see cref="CudaDeviceProperties.Integrated"/>: DGX Spark GB10, Jetson) the host's MemAvailable within the same
    /// limits is <see cref="DeviceMemoryInfo.StableAvailable"/>, the figure placements admit loads against (<see cref="AvailableMemory"/>):
    /// <c>cuMemGetInfo</c> counts the page cache as used there (#2869, <see cref="UnifiedMemory"/>).
    /// </remarks>
    public DeviceMemoryInfo GetMemoryInfo()
    {
        Enter();
        nuint free;
        nuint total;
        CudaApi.Check(CudaApi.cuMemGetInfo(&free, &total), "cuMemGetInfo");
        return Memory((long)free, (long)total, Interlocked.Read(ref _used), _budget, Limits.DeviceMemory, ReusableDriverBytes,
            Properties.Integrated ? HostMemory.Available() : null, UnifiedMemory.Enabled);
    }

    /// <summary>
    /// The figures <see cref="GetMemoryInfo"/> reports: total capped by <paramref name="memoryCap"/>, usage the device-wide figure (what a
    /// memory bar shows), available the smaller of the driver's free memory plus <paramref name="reusable"/> and what the budget and cap
    /// leave after <paramref name="ours"/>; the budget is set so that Available = Budget − Usage. With <paramref name="hostAvailable"/> (an
    /// integrated device) the host's figure within the same limits becomes <see cref="DeviceMemoryInfo.StableAvailable"/>
    /// (<see cref="UnifiedMemory.Apply(DeviceMemoryInfo, long, long, long?, bool)"/>).
    /// </summary>
    /// <param name="free">cuMemGetInfo's free bytes.</param>
    /// <param name="total">cuMemGetInfo's total bytes.</param>
    /// <param name="ours">This device instance's allocations.</param>
    /// <param name="budget">The configured budget (<see cref="DeviceOptions.MemoryBudget"/>).</param>
    /// <param name="memoryCap">The device memory cap (<see cref="DeviceMemoryLimits.DeviceMemory"/>); null for none.</param>
    /// <param name="reusable">Driver memory the device keeps for reuse (<see cref="ReusableDriverBytes"/>).</param>
    /// <param name="hostAvailable">The host's MemAvailable on an integrated device; null on a discrete one (or when unknown).</param>
    /// <param name="unifiedEnabled">Whether the host figure counts (<see cref="UnifiedMemory.Enabled"/>).</param>
    internal static DeviceMemoryInfo Memory(long free, long total, long ours, long budget, long? memoryCap, long reusable, long? hostAvailable, bool unifiedEnabled)
    {
        long capacity = DeviceMemoryLimits.Apply(total, memoryCap);
        long room = Math.Min(budget, capacity) - ours;
        long usage = Math.Max(ours, total - free);
        long available = Math.Max(0, Math.Min(free + reusable, room));
        var info = new DeviceMemoryInfo(capacity, usage + available, usage, ours, true);
        return UnifiedMemory.Apply(info, Math.Max(0, room), reusable, hostAvailable, unifiedEnabled);
    }

    public OpSupport Supports(Node node) => GraphLowerer.Supports(node);

    public DeviceProfile CreateProfile()
    {
        var properties = new Dictionary<string, string>(Info.Capabilities)
        {
            ["uuid"] = Info.Uuid ?? "",
        };
        return Code.CreateProfile(Info, properties);
    }

    /// <summary>
    /// State buffers per compiled graph (<see cref="CompileOptions.StateScope"/>): the first segment of the graph that uses a state allocates
    /// (and frees) its buffer, the later ones reuse it.
    /// </summary>
    internal System.Runtime.CompilerServices.ConditionalWeakTable<object, Dictionary<Models.StateDefinition, CudaBuffer>> SharedStates { get; } = new();

    private CudaWeightUploader? _streamUploader;
    /// <summary>Host ranges registered for streamed weights (start address to length and holders), and their total.</summary>
    private readonly Dictionary<nint, (long Bytes, int Holders)> _registered = [];
    private long _registeredBytes;

    /// <summary>
    /// Bytes of mapped weight files that streamed segments may page-lock for direct copies (<see cref="TryRegisterHost(byte*, long, bool)"/>): the pinned host
    /// memory limit when one is set, else half of the memory available to the process. The pages cannot be reclaimed while locked; they are
    /// the experts the CPU reads at every step of an offloaded model, which must stay in memory for it to run at speed anyway.
    /// </summary>
    private long RegisterBudget => Limits.PinnedHostMemory ?? GC.GetGCMemoryInfo().TotalAvailableMemoryBytes / 2;

    /// <summary>
    /// Page-locks <paramref name="bytes"/> of read-only host memory at <paramref name="start"/> (page aligned; a mapped weight file) so the
    /// device copies from it directly, within <see cref="RegisterBudget"/>; a range registered before gains a holder. False when the budget or
    /// the driver refuses (the caller then copies through staging memory).
    /// </summary>
    /// <param name="start">The first byte.</param>
    /// <param name="bytes">Bytes to lock.</param>
    /// <param name="committed">
    /// The range is memory the process already committed (the expert cache's slots): locking it adds no memory use, so only an explicit
    /// <see cref="DeviceMemoryLimits.PinnedHostMemory"/> caps it, not the default half of the process memory meant for mapped files. It is
    /// also written after it is locked, so it locks writable instead of read-only.
    /// </param>
    internal bool TryRegisterHost(byte* start, long bytes, bool committed = false) => TryRegisterHost(start, bytes, out _, committed);

    /// <inheritdoc cref="TryRegisterHost(byte*, long, bool)"/>
    /// <param name="start">The first byte.</param>
    /// <param name="bytes">Bytes to lock.</param>
    /// <param name="overBudget">True when the budget refused the range (false when the driver did, or the range was locked).</param>
    /// <param name="committed">As for <see cref="TryRegisterHost(byte*, long, bool)"/>.</param>
    internal bool TryRegisterHost(byte* start, long bytes, out bool overBudget, bool committed = false)
    {
        overBudget = false;
        lock (_registered)
        {
            if (_registered.TryGetValue((nint)start, out var entry) && entry.Bytes == bytes)
            {
                _registered[(nint)start] = (bytes, entry.Holders + 1);
                return true;
            }

            long budget = committed ? Limits.PinnedHostMemory ?? long.MaxValue : RegisterBudget;
            if (_registeredBytes + bytes > budget)
            {
                overBudget = true;
                return false;
            }

            Enter();
            // Mapped weight files are only read, so they lock read-only. The cache's slots are written by the CPU (disk reads) after they are
            // locked, and the driver refuses a read-only lock of such memory (CUDA_ERROR_NOT_SUPPORTED for the anonymous pool on the
            // RTX 4090 and RTX PRO 6000 drivers), which left every sparse GPU twin of disk experts uncompiled.
            // Devices without read-only registration (READ_ONLY_HOST_REGISTER_SUPPORTED 0: RTX 4090 on Linux driver 610) refuse every
            // read-only lock (CUDA_ERROR_NOT_SUPPORTED), as do others for anonymous memory: writable memory (weights in native memory or on
            // the pinned object heap) then locks read-write; a read-only file mapping refuses that too (#1009). Where the device reports no
            // read-only registration, only the read-write lock is tried (#1427).
            uint flags = committed || !ReadOnlyHostRegister ? 0 : CudaApi.MemHostRegisterReadOnly;
            if (CudaApi.cuMemHostRegister(start, (nuint)bytes, flags) != 0 && (flags == 0 || CudaApi.cuMemHostRegister(start, (nuint)bytes, 0) != 0))
            {
                return false;
            }

            _registered[(nint)start] = (bytes, 1);
            _registeredBytes += bytes;
            return true;
        }
    }

    /// <summary>Gives up a hold from <see cref="TryRegisterHost(byte*, long, bool)"/>; the last one unregisters the range.</summary>
    internal void UnregisterHost(byte* start)
    {
        lock (_registered)
        {
            if (!_registered.TryGetValue((nint)start, out var entry))
            {
                return;
            }

            if (entry.Holders > 1)
            {
                _registered[(nint)start] = (entry.Bytes, entry.Holders - 1);
                return;
            }

            _registered.Remove((nint)start);
            _registeredBytes -= entry.Bytes;
            if (IsDisposed)
            {
                return;
            }

            Enter();
            CudaApi.cuMemHostUnregister(start);
        }
    }

    private CudaStagedCopier? _stagedCopier;
    private bool _stagedCopierTried;
    private int _readOnlyRegister = -1;
    private int _registerExplained;

    /// <summary>
    /// The copier that queues copies of pageable host memory without taking the calling thread (<see cref="CudaStagedCopier"/>), shared by
    /// the device's sparse segments for the expert banks <see cref="TryRegisterHost(byte*, long, bool)"/> could not page-lock (#1427, with
    /// <c>SHARPLIGHT_CUDA_STAGED_COPIES=1</c>); created on first use, null when the page-locked slots are refused. Hold
    /// <see cref="StreamLock"/> while using it.
    /// </summary>
    internal CudaStagedCopier? StagedCopier()
    {
        lock (StreamLock)
        {
            if (!_stagedCopierTried)
            {
                _stagedCopierTried = true;
                Enter();
                _stagedCopier = CudaStagedCopier.TryCreate(this);
            }

            return _stagedCopier;
        }
    }

    private CudaHostGather? _hostGather;
    private bool _hostGatherTried;
    private int _pageableAccess = -1;

    /// <summary>
    /// The kernel that copies pageable host memory the device reads directly (<see cref="CudaHostGather"/>, #1432), shared by the device's
    /// sparse segments for the expert banks <see cref="TryRegisterHost(byte*, long, bool)"/> could not page-lock on a driver with
    /// <see cref="PageableMemoryAccess"/>; loaded on first use, null when the driver refuses it. Hold <see cref="StreamLock"/> while using it.
    /// </summary>
    internal CudaHostGather? HostGather()
    {
        lock (StreamLock)
        {
            if (!_hostGatherTried)
            {
                _hostGatherTried = true;
                Enter();
                _hostGather = CudaHostGather.TryCreate(this);
            }

            return _hostGather;
        }
    }

    /// <summary>
    /// Whether the device reads pageable host memory directly (<c>CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS</c>: HMM on Linux). 1 with driver
    /// 610.57 (open kernel module) on the RTX 4090 and RTX PRO 6000, which have no <see cref="ReadOnlyHostRegister"/>; 0 with driver 595.112 on
    /// the RTX 5090 (#1427).
    /// </summary>
    internal bool PageableMemoryAccess
    {
        get
        {
            if (_pageableAccess < 0)
            {
                int value;
                _pageableAccess = CudaApi.cuDeviceGetAttribute(&value, CuDeviceAttribute.PageableMemoryAccess, Properties.Ordinal) == 0 && value != 0 ? 1 : 0;
            }

            return _pageableAccess == 1;
        }
    }

    /// <summary>
    /// Whether sparse expert compilations copy expert banks the driver cannot page-lock with <see cref="HostGather"/> where the device has
    /// <see cref="PageableMemoryAccess"/> (<c>SHARPLIGHT_CUDA_HMM_COPIES=1</c>; settable for tests, before compiling).
    /// </summary>
    internal bool HmmExpertCopies { get; set; } = DiagnosticSwitches.HmmCopies;

    /// <summary>
    /// Sets up the device's mappings of the pages of a pageable host range (<see cref="CudaApi.cuMemPrefetchAsync"/> to this device; a shared
    /// file mapping's pages stay in host memory), so that <see cref="HostGather"/>'s kernels read them over the bus without page faults: a
    /// fault is serviced by the CPU at ~0.3 GB/s, the prefetch maps ~3.3 GB/s (RTX 4090, docs/benchmarks/1432.md). Pages the kernel later
    /// finds unmapped (reclaimed and read back) fault and are mapped again. Returns false when the driver refuses.
    /// </summary>
    internal bool MapForDevice(nint start, long bytes)
    {
        Enter();
        var device = new CuMemLocation { Type = CudaApi.MemLocationTypeDevice, Id = Properties.Ordinal };
        return CudaApi.cuMemPrefetchAsync((ulong)start, (nuint)bytes, device, 0, Stream) == 0;
    }

    /// <summary>
    /// Whether sparse expert compilations copy expert banks the driver cannot page-lock through <see cref="StagedCopier"/> instead of being
    /// dropped (<c>SHARPLIGHT_CUDA_STAGED_COPIES=1</c>; settable for tests, before compiling).
    /// </summary>
    internal bool StagedExpertCopies { get; set; } = DiagnosticSwitches.StagedCopies;

    /// <summary>
    /// Whether the driver page-locks read-only host memory (<c>CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED</c>), which mapped weight
    /// files need (they are mapped read-only, and a read-write lock of them fails too). 0 with driver 610.57 (open kernel module, HMM on) on
    /// the RTX 4090 and RTX PRO 6000; 1 with driver 595.112 on the RTX 5090 (#1427).
    /// </summary>
    internal bool ReadOnlyHostRegister
    {
        get
        {
            if (_readOnlyRegister < 0)
            {
                int value;
                _readOnlyRegister = CudaApi.cuDeviceGetAttribute(&value, CuDeviceAttribute.ReadOnlyHostRegisterSupported, Properties.Ordinal) == 0 && value != 0 ? 1 : 0;
            }

            return _readOnlyRegister == 1;
        }
    }

    /// <summary>
    /// Says once per device on <paramref name="log"/> (a load's timing log) that its driver cannot page-lock mapped weights and what follows.
    /// </summary>
    internal void ExplainNoReadOnlyRegister(Action<string>? log)
    {
        if (log is null || ReadOnlyHostRegister || Interlocked.Exchange(ref _registerExplained, 1) != 0)
        {
            return;
        }

        string split = PageableMemoryAccess && HmmExpertCopies
            ? "expert passes with experts on the CPU copy the selected experts by GPU reads of the mapping (HMM, PAGEABLE_MEMORY_ACCESS = 1, "
              + "SHARPLIGHT_CUDA_HMM_COPIES=1; the banks are mapped for the device at load)"
            : "expert passes with experts on the CPU are not split with the GPU (SHARPLIGHT_CUDA_STAGED_COPIES=1 splits them, copying the "
              + "selected experts through page-locked staging"
              + (PageableMemoryAccess ? "; SHARPLIGHT_CUDA_HMM_COPIES=1 by GPU reads of the mapping, the device having HMM)" : ")");
        log($"[load] {Info.Name}: the driver cannot page-lock read-only memory (READ_ONLY_HOST_REGISTER_SUPPORTED = 0, driver "
            + $"{Properties.DriverText}), so the mapped weights of streamed segments are copied through staging on the calling thread and "
            + split);
    }

    /// <summary>Serializes the use of the streaming uploader (<see cref="StreamUploader"/>).</summary>
    internal Lock StreamLock { get; } = new();

    /// <summary>
    /// The uploader that segments streaming their weights (<see cref="CompileOptions.StreamWeights"/>) share, created on first use with
    /// full-size staging buffers; hold <see cref="StreamLock"/> while using it. The context must be current.
    /// </summary>
    internal CudaWeightUploader StreamUploader(long largestRow)
    {
        if (_streamUploader is { } uploader && uploader.StagingSize >= largestRow)
        {
            return uploader;
        }

        _streamUploader?.Dispose();
        return _streamUploader = new CudaWeightUploader(this, long.MaxValue, largestRow);
    }

    /// <summary>Per <see cref="CompileOptions.StateScope"/>: the activation buffers its segments on this device share, by buffer name.</summary>
    internal System.Runtime.CompilerServices.ConditionalWeakTable<object, Dictionary<string, SharedArena<CudaBuffer>>> SharedArenas { get; } = new();

    /// <inheritdoc />
    public ICompiledSegment Compile(GraphSegment segment, CompileOptions options)
    {
        var cache = options.CacheFor?.Invoke(this) ?? _ownArtifacts.For(this);
        var program = Code.Lower(segment, this, options, cache, out var kernels);
        options.CancellationToken.ThrowIfCancellationRequested();

        Interlocked.Add(ref _kernelsNeeded, kernels.Count);
        Interlocked.Add(ref _kernelsFromCache, kernels.Count(k => k.FromCache));
        // Slang and NVRTC keep compiling in the background while the weights are uploaded; kernels are loaded as they complete.
        var compiling = new LoadProgressCounter(options.Progress, LoadStage.Compiling, kernels.Count, Info.Name, kernels.Count(k => k.FromCache));
        var deviceStage = new LoadProgressCounter(options.Progress, LoadStage.DeviceCompiling, kernels.Count, Info.Name);
        var loading = LoadKernels(kernels, cache, compiling, deviceStage, options.CancellationToken);
        CudaSegment compiled;
        try
        {
            compiled = new CudaSegment(this, segment, program, options);
        }
        catch
        {
            TaskWaiting.WaitQuietly(loading);
            throw;
        }

        var waitTimer = Stopwatch.StartNew();
        try
        {
            loading.GetAwaiter().GetResult();
        }
        catch
        {
            compiled.Dispose();
            throw;
        }

        if (DiagnosticSwitches.TimingLog(options) is { } timingLog)
        {
            var (nvrtcKernels, nvrtcTime) = NvrtcTranslator.Statistics;
            timingLog($"[load] kernels segment {segment.Index}: waited {waitTimer.ElapsedMilliseconds} ms for {kernels.Count} kernels; slang {SlangCompiler.Statistics}; nvrtc {nvrtcKernels} kernels {nvrtcTime.TotalMilliseconds:F0} ms; {CubinsLinked} linked, {CubinsFromCache} cubins cached, {(double)KernelLoadTicks / Stopwatch.Frequency * 1000:F0} ms summed");
        }

        return compiled;
    }

    /// <summary>Loads the modules of <paramref name="kernels"/> in parallel on dedicated threads, waiting for kernels that are still compiling.</summary>
    /// <exception cref="KernelCompilationException">Slang, NVRTC or the driver rejected one of the kernels.</exception>
    // Threads of their own, not the thread pool: the bodies block until Slang / NVRTC deliver the kernel, which made the pool of a
    // hosting process grow to 150+ threads and starved its awaited work for seconds (#386).
    private Task LoadKernels(IReadOnlyList<CompiledKernel> kernels, ICompilationCache? cache, LoadProgressCounter compiling, LoadProgressCounter device, CancellationToken ct)
        => LoadThreads.ForEachAsync(kernels, Environment.ProcessorCount, kernel =>
        {
            kernel.Wait(ct);
            compiling.Add();
            Kernel(kernel, cache);
            device.Add();
        }, ct);

    /// <summary>The loaded kernel of <paramref name="kernel"/>, loaded on first use (thread-safe).</summary>
    /// <param name="kernel">The compiled kernel (PTX).</param>
    /// <param name="cache">The model-level cache the cubin is looked up in and recorded into, or null.</param>
    internal CudaKernel Kernel(CompiledKernel kernel, ICompilationCache? cache = null)
        => _kernels.GetOrAdd(kernel.CacheKey, _ => new Lazy<CudaKernel>(() => LoadKernel(kernel, cache))).Value;

    /// <summary>
    /// True when segments replay repeated steps as CUDA graphs (<see cref="DeviceFeatures.LaunchGraphs"/>, on unless disabled with
    /// <c>SHARPLIGHT_DISABLE_FEATURES</c> or the device options).
    /// </summary>
    internal bool LaunchGraphs { get; }

    /// <summary>
    /// True while copies from page-locked memory may go in one batched call (<c>cuMemcpyBatchAsync</c>, drivers from CUDA 13.0); turned
    /// off for the device when the driver refuses one (<see cref="RefuseBatchedCopies"/>).
    /// </summary>
    internal bool BatchesCopies { get; private set; }

    /// <summary>Stops batching copies after the driver refused a batch.</summary>
    internal void RefuseBatchedCopies() => BatchesCopies = false;

    /// <summary>
    /// True when kernels that wait for the previous launch themselves (<see cref="CudaKernel.WaitsForPrevious"/>) are launched as its
    /// programmatic dependents (<see cref="DeviceFeatures.DependentLaunches"/>: compute capability 9.0 and later, on unless disabled with
    /// <c>SHARPLIGHT_DISABLE_FEATURES</c> or the device options; switched off for the device when the driver has no <c>cuLaunchKernelEx</c>).
    /// </summary>
    internal bool DependentLaunches { get; set; }

    /// <summary>The cuBLASLt handle of the library GEMMs, created on first use (null when cuBLASLt is not installed).</summary>
    internal CudaBlas? Blas => _blas.Value;

    private CudaKernel LoadKernel(CompiledKernel kernel, ICompilationCache? cache)
    {
        if (LibraryKernel.TryParse(kernel.Code, out string operation, out var parameters))
        {
            return LoadLibraryKernel(operation, parameters);
        }

        var ptx = CudaPtx.Parse(kernel.Code, $"{kernel.Name}:{kernel.EntryPoint}");
        long start = Stopwatch.GetTimestamp();
        Enter();
        string cubinKey = CubinKeyPrefix + kernel.CacheKey;
        byte[]? cubin = null;
        bool arch = false;
        if (_kernelBinaries && ((cache is not null && cache.TryGet(cubinKey, out var stored)) || (StoredCubins is { } cubins && cubins.TryGet(cubinKey, out stored))))
        {
            cubin = stored.ToArray();
            Interlocked.Increment(ref CubinsFromCache);
        }
        else if (_kernelBinaries && cache is not null && cache.TryGet(CudaCodeGenerator.ArchCubinKeyPrefix + kernel.CacheKey, out var archStored))
        {
            cubin = archStored.ToArray();
            arch = true;
        }

        if (cubin is null && _kernelBinaries)
        {
            cubin = MachineCode(ptx, $"{kernel.Name}:{kernel.EntryPoint}");
            Interlocked.Increment(ref CubinsLinked);
            cache?.Put(cubinKey, cubin);
        }

        nint module;
        int loaded = LoadModule(cubin ?? NvrtcCode(ptx) ?? ptx.Code, &module);
        if (arch && loaded == 0)
        {
            Interlocked.Increment(ref ArchCubinsLoaded);
        }
        else if (arch)
        {
            // A cubin of a newer CUDA major version than the driver's: link the PTX as without it.
            Interlocked.Increment(ref ArchCubinsRejected);
            if (DiagnosticSwitches.Trace)
            {
                Console.Error.WriteLine($"[cuda] kernel {kernel.Name}:{kernel.EntryPoint}: the driver rejected its {CudaCodeGenerator.ArchOf(Properties.ComputeCapability)} cubin ({CudaApi.ErrorText(loaded)}); linking the PTX");
            }

            cubin = MachineCode(ptx, $"{kernel.Name}:{kernel.EntryPoint}");
            Interlocked.Increment(ref CubinsLinked);
            cache?.Put(cubinKey, cubin);
            loaded = LoadModule(cubin, &module);
        }

        if (loaded == 0)
        {
            Interlocked.Increment(ref ModulesLoaded);
        }

        if (loaded != 0)
        {
            throw new KernelCompilationException($"The CUDA driver could not load kernel {kernel.Name}:{kernel.EntryPoint} ({kernel.CacheKey}): {CudaApi.ErrorText(loaded)}");
        }

        nint function;
        fixed (byte* name = Encoding.UTF8.GetBytes(ptx.Function + "\0"))
        {
            CudaApi.Check(CudaApi.cuModuleGetFunction(&function, module, name), $"cuModuleGetFunction({ptx.Function})");
        }

        int maxThreads;
        CudaApi.Check(CudaApi.cuFuncGetAttribute(&maxThreads, CudaApi.FunctionMaxThreadsPerBlock, function), "cuFuncGetAttribute");
        if (ptx.ThreadsX * ptx.ThreadsY * ptx.ThreadsZ > maxThreads)
        {
            CudaApi.cuModuleUnload(module);
            throw new KernelCompilationException($"Kernel {kernel.Name}:{kernel.EntryPoint} needs {ptx.ThreadsX * ptx.ThreadsY * ptx.ThreadsZ} threads per block; its registers allow {maxThreads}.");
        }

        if (ptx.SharedBytes > 0)
        {
            int result = CudaApi.cuFuncSetAttribute(function, CudaApi.FunctionMaxDynamicSharedSizeBytes, ptx.SharedBytes);
            if (result != 0)
            {
                CudaApi.cuModuleUnload(module);
                throw new KernelCompilationException($"Kernel {kernel.Name}:{kernel.EntryPoint} needs {ptx.SharedBytes} bytes of shared memory: {CudaApi.ErrorText(result)}");
            }
        }

        // Blocks of the kernel resident on the GPU at once (0 when unknown): a launch beyond them runs in several waves.
        int perSm = 0;
        int residentBlocks = CudaApi.cuOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, function, (int)(ptx.ThreadsX * ptx.ThreadsY * ptx.ThreadsZ), (nuint)ptx.SharedBytes) == 0
            ? perSm * Properties.Multiprocessors
            : 0;
        int staticShared = 0;
        long sharedPerBlock = CudaApi.cuFuncGetAttribute(&staticShared, CudaApi.FunctionSharedSizeBytes, function) == 0
            ? staticShared + ptx.SharedBytes > 0 ? staticShared + ptx.SharedBytes + Properties.ReservedSharedMemoryPerBlock : 0
            : Properties.MaxSharedMemoryPerMultiprocessor + 1;   // unknown: fits no split, never placed early
        Interlocked.Add(ref KernelLoadTicks, Stopwatch.GetTimestamp() - start);
        if (DiagnosticSwitches.Trace)
        {
            int registers = 0;
            CudaApi.cuFuncGetAttribute(&registers, CudaApi.FunctionRegisters, function);
            Console.Error.WriteLine($"[cuda] kernel {kernel.Name}:{kernel.EntryPoint} {kernel.CacheKey[..12]} block {ptx.ThreadsX}x{ptx.ThreadsY}x{ptx.ThreadsZ} (max {maxThreads}), {registers} registers, " +
                                    $"static shared {staticShared} B, dynamic shared {ptx.SharedBytes} B, {perSm} blocks per SM in {Stopwatch.GetElapsedTime(start).TotalMilliseconds:F1} ms");
        }

        return new CudaKernel(module, function, ptx.ThreadsX, ptx.ThreadsY, ptx.ThreadsZ, ptx.SharedBytes) { TensorMaps = ptx.TensorMaps, WaitsForPrevious = ptx.WaitsForPrevious, HasIndependentPrologue = ptx.HasIndependentPrologue, ResidentBlocks = residentBlocks, BlocksPerMultiprocessor = residentBlocks > 0 ? perSm : 0, SharedPerBlock = sharedPerBlock };
    }

    /// <summary>
    /// Loads a module from a cubin or PTX image; returns the driver's result (0 = loaded). The device memory a cubin's module takes stays taken
    /// while the device keeps the kernel (<see cref="_kernels"/>, until disposal) and counts toward <see cref="ReusableDriverBytes"/>. A PTX image
    /// (the driver compiles it, which may take seconds) is loaded without holding off the other loads and allocations, and not counted.
    /// </summary>
    private int LoadModule(byte[] image, nint* module)
    {
        if (image is not [0x7F, (byte)'E', (byte)'L', (byte)'F', ..])
        {
            fixed (byte* source = image)
            {
                return CudaApi.cuModuleLoadData(module, source);
            }
        }

        int loaded = 0;
        nint loadedModule = 0;
        long bytes = MeasureDriverMemory(() =>
        {
            nint m;
            fixed (byte* data = image)
            {
                loaded = CudaApi.cuModuleLoadData(&m, data);
            }

            loadedModule = m;
        }, MaxModuleBytes(image.Length));
        *module = loadedModule;
        if (loaded == 0)
        {
            Interlocked.Add(ref _moduleBytes, bytes);
        }

        return loaded;
    }

    /// <summary>
    /// Device memory the driver keeps for this device's reuse: the modules of the kernels the device keeps loaded (a later compilation that
    /// launches the same kernels loads nothing), the cuBLASLt handle, and the part of the pool the driver keeps the memory of the segments'
    /// destroyed streams in that no stream uses now (later streams come from it: a placement of 67 segment streams took 36 MiB, the next one
    /// 2 MiB). Each is measured as the drop of the driver's free memory across its call, with buffer allocations and frees held off
    /// (<see cref="_driverMemoryLock"/>) and at most what the object can take, so that other processes' allocations add little.
    /// </summary>
    internal long ReusableDriverBytes
    {
        get
        {
            long pool = Interlocked.Read(ref _streamPoolBytes);
            int peak = Volatile.Read(ref _peakStreams);
            long idlePool = peak <= 0 ? 0 : pool * Math.Max(0, peak - Volatile.Read(ref _liveStreams)) / peak;
            return Interlocked.Read(ref _moduleBytes) + Volatile.Read(ref _libraryBytes) + idlePool;
        }
    }

    /// <summary>Most device memory one stream is counted with in <see cref="ReusableDriverBytes"/> (the driver grows its pool by 2-4 MiB).</summary>
    private const long MaxStreamBytes = 4L << 20;

    /// <summary>Most device memory the cuBLASLt handle is counted with in <see cref="ReusableDriverBytes"/>.</summary>
    private const long MaxLibraryBytes = 64L << 20;

    /// <summary>Most device memory a module of <paramref name="imageBytes"/> is counted with in <see cref="ReusableDriverBytes"/>: its image in the driver's 2 MiB pages, and one page more.</summary>
    private static long MaxModuleBytes(long imageBytes) => ((imageBytes + (2L << 20) - 1) / (2L << 20) + 1) * (2L << 20);

    /// <summary>
    /// Runs <paramref name="call"/> (a driver call that takes device memory of its own) with buffer allocations and frees held off, and returns
    /// the drop of the driver's free memory across it, between 0 and <paramref name="most"/>.
    /// </summary>
    private long MeasureDriverMemory(Action call, long most)
    {
        lock (_driverMemoryLock)
        {
            nuint before;
            nuint after;
            nuint total;
            bool measured = CudaApi.cuMemGetInfo(&before, &total) == 0;
            call();
            measured &= CudaApi.cuMemGetInfo(&after, &total) == 0;
            return measured ? Math.Clamp((long)before - (long)after, 0, most) : 0;
        }
    }

    /// <summary>
    /// Creates a segment's stream (non-blocking); returns the driver's result (0 = created). The memory the driver takes for it counts toward
    /// <see cref="ReusableDriverBytes"/> once the stream is destroyed (<see cref="DestroyStream"/>): the driver keeps it for the next streams.
    /// </summary>
    internal int CreateStream(out nint stream)
    {
        int created = 0;
        nint s = 0;
        long bytes = MeasureDriverMemory(() =>
        {
            nint created1;
            created = CudaApi.cuStreamCreate(&created1, CudaApi.StreamNonBlocking);
            s = created1;
        }, MaxStreamBytes);
        stream = s;
        if (created == 0)
        {
            lock (_driverMemoryLock)
            {
                _streamPoolBytes += bytes;
                _peakStreams = Math.Max(_peakStreams, ++_liveStreams);
            }
        }

        return created;
    }

    /// <summary>Destroys a stream of <see cref="CreateStream"/>.</summary>
    internal void DestroyStream(nint stream)
    {
        CudaApi.cuStreamDestroy(stream);
        lock (_driverMemoryLock)
        {
            _liveStreams--;
        }
    }

    /// <summary>A library kernel: the library GEMM on cuBLASLt (no module).</summary>
    /// <exception cref="KernelCompilationException">The operation is not a library GEMM of a supported type, or cuBLASLt is not installed.</exception>
    private CudaKernel LoadLibraryKernel(string operation, IReadOnlyDictionary<string, string> parameters)
    {
        if (operation != "gemm" || CudaBlas.DataType(parameters["a"]) is not { } type)
        {
            throw new KernelCompilationException($"Library kernel {operation} ({string.Join(' ', parameters.Select(p => $"{p.Key}={p.Value}"))}) is not supported by the CUDA provider.");
        }

        if (Blas is null)
        {
            throw new KernelCompilationException("The library GEMM needs cuBLASLt (package Sharplight.Cuda.Blas), which is not installed.");
        }

        return new CudaKernel(0, 0, 1, 1, 1, 0)
        {
            Library = new CudaLibraryGemm(type, long.Parse(parameters["n"], CultureInfo.InvariantCulture), long.Parse(parameters["k"], CultureInfo.InvariantCulture)),
        };
    }

    /// <summary>The kernel's machine code for this GPU: NVRTC's (<see cref="CudaPtx.Cubin"/>) when it is for this GPU, else the driver's.</summary>
    private byte[] MachineCode(CudaPtx ptx, string what) => NvrtcCode(ptx) ?? Link(ptx, what);

    /// <summary>The machine code NVRTC compiled with the kernel's PTX when it is for this GPU's compute capability, else null.</summary>
    private byte[]? NvrtcCode(CudaPtx ptx) => ptx.Cubin is { } code && ptx.CubinCapability == Properties.ComputeCapability ? code : null;

    /// <summary>Compiles PTX into a cubin for this GPU with the driver's JIT linker. The context must be current.</summary>
    /// <exception cref="KernelCompilationException">The driver rejected the PTX (e.g. a PTX version newer than the driver).</exception>
    private static byte[] Link(CudaPtx ptx, string what)
    {
        var errorLog = new byte[LinkLogBytes];
        fixed (byte* log = errorLog)
        fixed (byte* code = ptx.Code)
        {
            var options = stackalloc CuJitOption[] { CuJitOption.ErrorLogBuffer, CuJitOption.ErrorLogBufferSizeBytes };
            var values = stackalloc void*[] { log, (void*)LinkLogBytes };
            nint state;
            CudaApi.Check(CudaApi.cuLinkCreate(2, options, values, &state), "cuLinkCreate");
            try
            {
                int result = CudaApi.cuLinkAddData(state, CudaApi.JitInputPtx, code, (nuint)ptx.Code.Length, null, 0, null, null);
                if (result == 0)
                {
                    void* cubin;
                    nuint size;
                    result = CudaApi.cuLinkComplete(state, &cubin, &size);
                    if (result == 0)
                    {
                        return new ReadOnlySpan<byte>(cubin, (int)size).ToArray();
                    }
                }

                string detail = Encoding.UTF8.GetString(errorLog).TrimEnd('\0');
                string hint = result == (int)CuResult.UnsupportedPtxVersion
                    ? " The PTX was generated by a newer NVRTC than this driver supports: update the NVIDIA driver (see docs/cuda.md)." : "";
                throw new KernelCompilationException($"The CUDA driver could not compile kernel {what}: {CudaApi.ErrorText(result)}.{hint}\n{detail}");
            }
            finally
            {
                CudaApi.cuLinkDestroy(state);
            }
        }
    }

    /// <summary>
    /// The device stage: a cubin for every kernel of <paramref name="portable"/> (PTX), compiled for this GPU by the driver
    /// (<see cref="CudaProvider.CompileDeviceSpecificAsync"/>).
    /// </summary>
    internal DeviceCodeSet CompileDeviceCode(PortableCodeSet portable, CancellationToken cancellationToken)
    {
        var kernels = portable.Entries.Where(e => e.Key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal)).ToList();
        if (kernels.Count == 0 || !_kernelBinaries)
        {
            return DeviceCodeSet.Empty(Info.Provider, Info.Name);
        }

        Enter();
        var entries = new Dictionary<string, ReadOnlyMemory<byte>>();
        foreach (var (key, code) in kernels)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (LibraryKernel.TryParse(code.Span, out _, out _))
            {
                // Library kernels have no device code.
                continue;
            }

            var ptx = CudaPtx.Parse(code.ToArray(), key);
            entries[CubinKeyPrefix + key[SlangCompiler.KernelKeyPrefix.Length..]] = MachineCode(ptx, key);
        }

        var target = ArtifactTargets.Single(t => t.Kind == CubinKind);
        return new DeviceCodeSet(Info.Provider, Info.Name, target.Descriptor, entries);
    }

    /// <summary>
    /// The device stage of <see cref="CudaProvider.StoreDeviceCodeAsync"/>: one cubin per kernel in the artifact store, where loads of
    /// models without stored cubins look for them; cubins there or in <paramref name="stored"/> already are kept.
    /// </summary>
    internal DeviceCodeStorage StoreDeviceCode(PortableCodeSet portable, IArtifactSetStore? stored, IProgress<LoadProgress>? progress, CancellationToken cancellationToken)
    {
        var kernels = portable.Entries.Where(e => e.Key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal) && !LibraryKernel.TryParse(e.Value.Span, out _, out _)).ToList();
        if (kernels.Count == 0 || StoredCubins is not { } cubins)
        {
            return default;
        }

        var target = ArtifactTargets.Single(t => t.Kind == CubinKind);
        var model = stored is null ? [] : CompilationArtifacts.Matching(stored, target);
        var counter = new LoadProgressCounter(progress, LoadStage.DeviceCompiling, kernels.Count, Info.Name);
        Enter();
        int reused = 0;
        long bytes = 0;
        foreach (var (key, code) in kernels)
        {
            cancellationToken.ThrowIfCancellationRequested();
            string cubinKey = CubinKeyPrefix + key[SlangCompiler.KernelKeyPrefix.Length..];
            ReadOnlyMemory<byte> have = default;
            if (cubins.TryGet(cubinKey, out have) || model.Any(set => set.Entries.TryGet(cubinKey, out have)))
            {
                reused++;
            }
            else
            {
                have = MachineCode(CudaPtx.Parse(code.ToArray(), key), key);
                cubins.Put(cubinKey, have);
            }

            bytes += have.Length;
            counter.Add();
        }

        return new DeviceCodeStorage(kernels.Count, reused, bytes);
    }

    /// <summary>
    /// This device's cubin set in the artifact store (device code a host stored with <see cref="StoreDeviceCode"/>, e.g. for a model
    /// loaded straight from a GGUF file), or null without a store or kernel binaries.
    /// </summary>
    private FileCompilationCache? StoredCubins => _kernelBinaries ? ArtifactStore?.EntriesFor(ArtifactTargets.Single(t => t.Kind == CubinKind)) : null;

    /// <summary>The binary tier: one cubin per kernel, valid for the GPU model and CUDA driver it was compiled with.</summary>
    private ArtifactTarget CreateCubinTarget() => new(
        new Dictionary<string, string>
        {
            [ArtifactDescriptorKeys.Provider] = Info.Provider,
            [ArtifactDescriptorKeys.Tier] = ArtifactTiers.Binary,
            [ArtifactDescriptorKeys.Kind] = CubinKind,
            [ArtifactDescriptorKeys.DeviceName] = Info.Name,
            [ArtifactDescriptorKeys.Driver] = Info.Driver,
            [ArtifactDescriptorKeys.KernelAbi] = KernelAbiVersion,
        },
        [ArtifactDescriptorKeys.DeviceName, ArtifactDescriptorKeys.Driver, ArtifactDescriptorKeys.KernelAbi],
        [CubinKeyPrefix]);

    /// <summary>Allocates a zero-filled device buffer of at least 16 bytes (zeroed on <see cref="Stream"/>).</summary>
    /// <param name="bytes">The size.</param>
    /// <param name="purpose">What the buffer holds, for the error message.</param>
    /// <exception cref="DeviceOutOfMemoryException">The driver could not allocate the buffer, or it would exceed <see cref="DeviceMemoryLimits.DeviceMemory"/>.</exception>
    internal CudaBuffer Allocate(long bytes, string? purpose = null)
    {
        long size = Math.Max(16, (bytes + 15) & ~15L);
        Enter();
        if (Limits.DeviceMemory is { } cap && Interlocked.Read(ref _used) + size > cap)
        {
            throw OutOfMemory(size, purpose, "The device memory limit is reached.");
        }

        ulong pointer;
        int result;
        lock (_driverMemoryLock)
        {
            result = CudaApi.cuMemAlloc(&pointer, (nuint)size);
        }

        if (result != 0)
        {
            throw OutOfMemory(size, purpose, $"cuMemAlloc: {CudaApi.ErrorText(result)}.");
        }

        CudaApi.Check(CudaApi.cuMemsetD8Async(pointer, 0, (nuint)size, Stream), "cuMemsetD8Async");
        Interlocked.Add(ref _used, size);
        return new CudaBuffer(pointer, size);
    }

    internal DeviceOutOfMemoryException OutOfMemory(long size, string? purpose, string reason)
    {
        nuint free = 0;
        nuint total = 0;
        CudaApi.cuMemGetInfo(&free, &total);
        var details = new StringBuilder(reason);
        details.Append(CultureInfo.InvariantCulture,
            $" Device: {total / 1048576} MiB, free {free / 1048576} MiB (all processes), Sharplight {Interlocked.Read(ref _used) / 1048576} MiB.");
        if (!Limits.IsEmpty)
        {
            details.Append(CultureInfo.InvariantCulture, $" Limits: {Limits}.");
        }

        return new DeviceOutOfMemoryException(Info.Name, purpose ?? "device memory", size, details.ToString());
    }

    /// <summary>
    /// Host memory for staging copies: page-locked (fast asynchronous copies) while <see cref="DeviceMemoryLimits.PinnedHostMemory"/> and
    /// the system allow it, else pageable memory (the driver then copies through its own staging; still correct, slower).
    /// </summary>
    /// <param name="bytes">The size.</param>
    /// <param name="pinned">Whether the memory is page-locked; pass it to <see cref="FreeHost"/>.</param>
    internal byte* AllocateHost(long bytes, out bool pinned)
    {
        byte* memory = TryAllocatePinned(bytes);
        pinned = memory != null;
        return pinned ? memory : (byte*)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)bytes, 4096);
    }

    /// <summary>Page-locked host memory within <see cref="DeviceMemoryLimits.PinnedHostMemory"/>, or null when the cap or the system refuses it.</summary>
    internal byte* TryAllocatePinned(long bytes)
    {
        Enter();
        if (Limits.PinnedHostMemory is { } cap && Interlocked.Read(ref _pinnedUsed) + bytes > cap)
        {
            return null;
        }

        void* memory;
        if (CudaApi.cuMemAllocHost(&memory, (nuint)bytes) != 0)
        {
            return null;
        }

        Interlocked.Add(ref _pinnedUsed, bytes);
        return (byte*)memory;
    }

    /// <summary>Frees memory from <see cref="AllocateHost"/>.</summary>
    internal void FreeHost(byte* memory, long bytes, bool pinned)
    {
        if (memory == null)
        {
            return;
        }

        if (pinned)
        {
            // A reset context freed its page-locked memory with it.
            if (!IsDisposed)
            {
                CudaApi.cuMemFreeHost(memory);
            }

            Interlocked.Add(ref _pinnedUsed, -bytes);
        }
        else
        {
            System.Runtime.InteropServices.NativeMemory.AlignedFree(memory);
        }
    }

    /// <summary>
    /// Device memory the driver takes for one stream (measured on a Blackwell GPU with driver 595: 548 KiB per <c>cuStreamCreate</c>).
    /// </summary>
    internal const long StreamBytes = 576L << 10;

    /// <summary>Device memory the driver takes for an instantiated graph, per node (measured: ~4.8 KiB per kernel node) and per graph.</summary>
    internal const long GraphBytesPerNode = 5L << 10;

    /// <inheritdoc cref="GraphBytesPerNode"/>
    internal const long GraphBytes = 64L << 10;

    /// <summary>Device memory kept free besides a driver object's own (the driver allocates its pools in larger steps).</summary>
    private const long DriverMargin = 64L << 20;

    /// <summary>
    /// Device memory one segment costs beyond its buffers (<see cref="IComputeDevice.SegmentOverheadBytes"/>): its stream and the graphs of a
    /// few recorded step shapes (a layer's step is ~300 launches, ~1.5 MiB). Graph capture side streams are shared per device
    /// (<see cref="TryRentLanes"/>), and a segment whose graph does not fit runs its launches without one (<see cref="TryChargeDriverMemory"/>).
    /// </summary>
    public long SegmentOverheadBytes => 4L << 20;

    /// <summary>
    /// Counts <paramref name="bytes"/> of driver memory (streams, instantiated graphs) as this device's, when the device memory limit and the
    /// driver's free memory leave room for them (and <see cref="DriverMargin"/>); else counts nothing and returns false, and the caller does
    /// without the object (a graph capture runs its launches one by one). <see cref="ReleaseDriverMemory"/> gives the bytes back.
    /// </summary>
    internal bool TryChargeDriverMemory(long bytes)
    {
        Enter();
        if (Limits.DeviceMemory is { } cap && Interlocked.Read(ref _used) + bytes > cap)
        {
            return false;
        }

        nuint free;
        nuint total;
        if (CudaApi.cuMemGetInfo(&free, &total) == 0 && (long)free < bytes + DriverMargin)
        {
            return false;
        }

        Interlocked.Add(ref _used, bytes);
        return true;
    }

    /// <summary>Counts driver memory as <see cref="TryChargeDriverMemory"/> does, for an object the caller cannot do without.</summary>
    /// <exception cref="DeviceOutOfMemoryException">The device memory limit or the driver's free memory leaves no room for it.</exception>
    internal void ChargeDriverMemory(long bytes, string purpose)
    {
        if (!TryChargeDriverMemory(bytes))
        {
            throw OutOfMemory(bytes, purpose, "No device memory is left for the driver's objects.");
        }
    }

    /// <summary>Gives back driver memory counted by <see cref="TryChargeDriverMemory"/>.</summary>
    internal void ReleaseDriverMemory(long bytes) => Interlocked.Add(ref _used, -bytes);

    internal void Free(CudaBuffer buffer)
    {
        if (!buffer.Owned || buffer.Pointer == 0 || IsDisposed)
        {
            return;
        }

        Enter();
        lock (_driverMemoryLock)
        {
            CudaApi.cuMemFree(buffer.Pointer);
        }

        Interlocked.Add(ref _used, -buffer.Bytes);
    }

    /// <summary>
    /// The segment of each sharing scope (<see cref="CompileOptions.StateScope"/>: one compiled model) whose submitted execution has not been
    /// waited for yet, or null. The segments of one scope share activation arenas, states and streamed buffers, so they run one at a time;
    /// segments of different scopes (two decoders, the segments a worker hosts) share none of them and run side by side on their streams.
    /// </summary>
    private readonly System.Runtime.CompilerServices.ConditionalWeakTable<object, System.Runtime.CompilerServices.StrongBox<CudaSegment?>> _pending = new();

    /// <summary>The pending segment of the segments compiled without a scope.</summary>
    private readonly System.Runtime.CompilerServices.StrongBox<CudaSegment?> _unscopedPending = new();

    /// <summary>Where the pending segment of <paramref name="scope"/>'s segments is kept (see <see cref="_pending"/>).</summary>
    internal System.Runtime.CompilerServices.StrongBox<CudaSegment?> PendingOf(object? scope)
        => scope is null ? _unscopedPending : _pending.GetValue(scope, static _ => new());

    /// <summary>Waits for the uploads and initializations queued on <see cref="Stream"/>.</summary>
    internal void Synchronize()
    {
        Enter();
        CudaApi.Check(CudaApi.cuStreamSynchronize(Stream), "cuStreamSynchronize");
    }

    /// <summary>
    /// Side streams for a graph capture (<see cref="CudaConcurrentLanes"/>), shared by every segment of the device: a captured graph keeps
    /// its parallel branches, not the streams, so a set is needed only while a capture runs. Before, every segment created its own three
    /// streams, which a placement of many segments (a large mixture-of-experts model with its experts on the CPU) paid for in device memory.
    /// The caller has the device's context current and gives the set back with <see cref="ReturnLanes"/>.
    /// </summary>
    /// <returns>The set, or null when the driver has no device memory left for the streams (the caller then captures without side streams).</returns>
    internal CudaConcurrentLanes? TryRentLanes()
    {
        if (_lanes.TryTake(out var lanes))
        {
            return lanes;
        }

        if (!TryChargeDriverMemory(LanesBytes))
        {
            return null;
        }

        try
        {
            return new CudaConcurrentLanes();
        }
        catch (CudaException e) when (e.Result == CudaApi.ErrorOutOfMemory)
        {
            ReleaseDriverMemory(LanesBytes);
            return null;
        }
    }

    /// <summary>The driver memory of one set of side streams.</summary>
    private const long LanesBytes = (CudaConcurrentLanes.LaneCount + 1) * StreamBytes;

    /// <summary>Gives back a set of <see cref="TryRentLanes"/>; one whose capture failed is destroyed (its streams may still be joined to it).</summary>
    internal void ReturnLanes(CudaConcurrentLanes lanes, bool reusable)
    {
        if (reusable && !_disposed)
        {
            _lanes.Add(lanes);
        }
        else if (ContextReset)
        {
            ReleaseDriverMemory(LanesBytes);
        }
        else
        {
            lanes.Dispose();
            ReleaseDriverMemory(LanesBytes);
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        if (ContextReset)
        {
            // The reset destroyed the context with every object in it (#690); the handles may name the new context's objects by now.
            _lanes.Clear();
            _kernels.Clear();
            _streamUploader = null;
            // Its stream, events and page-locked slots went with the context; only the accounting of the slots is left.
            _stagedCopier?.Dispose();
            _stagedCopier = null;
            _hostGather = null;
            _disposed = true;
            CudaApi.cuDevicePrimaryCtxRelease(Properties.Ordinal);
            return;
        }

        CudaApi.cuCtxSetCurrent(_context);
        while (_lanes.TryTake(out var lanes))
        {
            lanes.Dispose();
        }

        if (_blas.IsValueCreated)
        {
            _blas.Value?.Dispose();
        }

        foreach (var kernel in _kernels.Values)
        {
            if (kernel.IsValueCreated && kernel.Value.Module != 0)
            {
                CudaApi.cuModuleUnload(kernel.Value.Module);
            }
        }

        _kernels.Clear();
        _streamUploader?.Dispose();
        _streamUploader = null;
        _stagedCopier?.Dispose();
        _stagedCopier = null;
        _hostGather?.Dispose();
        _hostGather = null;
        CudaApi.cuStreamDestroy(Stream);
        _disposed = true;
        CudaApi.cuDevicePrimaryCtxRelease(Properties.Ordinal);
    }
}
