using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using Sharplight.Graph;
using Sharplight.Metal.Interop;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;

namespace Sharplight.Metal;

/// <summary>An opened Metal device: the GPU's command queue, buffers and compute pipelines.</summary>
internal sealed unsafe class MetalDevice : IComputeDevice, IMappedWeightPrefetch
{
    private readonly ConcurrentDictionary<string, Lazy<MetalPipeline>> _pipelines = new();
    /// <summary>Records compilations that come without a model-level cache (graphs built in code) into the artifact store.</summary>
    private readonly CompilationArtifacts _ownArtifacts = new();
    /// <summary>Model-level cache key of the device stage's binary archive.</summary>
    internal const string BinaryArchiveKey = "metal/binary_archive";

    /// <summary>Artifact kind of the device stage.</summary>
    internal const string BinaryArchiveKind = "binary-archive";

    /// <summary>Version of the kernel argument layout, part of the device stage's identity.</summary>
    private const string KernelAbiVersion = "1";

    private readonly bool _kernelBinaries;
    private readonly Lock _archiveLock = new();
    private MetalBinaryArchive? _archive;
    /// <summary>Whether the artifact store's archive was looked at (once per device, under <see cref="_archiveLock"/>).</summary>
    private bool _storeOpened;

    /// <summary>Time spent opening the artifact store's archive (<see cref="OpenStoredArchive"/>), for <c>SHARPLIGHT_LOAD_TIMING</c>.</summary>
    private long _storedArchiveOpenTicks;
    /// <summary>
    /// The device's set in the artifact store (#655): one binary archive per pipeline (<see cref="StoredPipelineKey"/>, #683), consulted
    /// after <see cref="_archive"/>; null without a store.
    /// </summary>
    private FileCompilationCache? _storedPipelines;
    /// <summary>Records the pipelines this device compiles into the store, and when (null without a store).</summary>
    private PipelineArchiveRecorder? _recorder;
    private ArchiveSaveSchedule? _archiveSaves;

    /// <summary>Prefix of the artifact store keys of single pipelines (<see cref="StoredPipelineKey"/>).</summary>
    internal const string StoredPipelineKeyPrefix = "metal/pipeline/";

    /// <summary>
    /// The artifact store key of the archive holding the pipeline of the kernel with cache key <paramref name="kernelCacheKey"/>. The set
    /// is already specific to the GPU architecture, OS build and kernel ABI (<see cref="ArchiveTargetOf"/>), and the kernel's cache key
    /// identifies its MSL.
    /// </summary>
    internal static string StoredPipelineKey(string kernelCacheKey) => StoredPipelineKeyPrefix + kernelCacheKey;

    /// <summary>Prefix of the artifact store keys of segments' pipelines (<see cref="StoredSegmentKey"/>).</summary>
    internal const string StoredSegmentKeyPrefix = "metal/segment/";

    /// <summary>
    /// The artifact store key of the archive holding the pipelines of a compiled segment, by the cache keys of its kernels (order and
    /// repeats do not matter).
    /// </summary>
    internal static string StoredSegmentKey(IEnumerable<string> kernelCacheKeys)
        => StoredSegmentKeyPrefix + Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(string.Join('\n', kernelCacheKeys.Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal)))));

    /// <summary>Pipelines taken from a binary archive, the model's or the artifact store's (diagnostics, tests).</summary>
    internal int PipelinesFromArchive;

    /// <summary>Pipelines of <see cref="PipelinesFromArchive"/> taken from the artifact store's archive (diagnostics, tests; #655).</summary>
    internal int PipelinesFromStoredArchive;

    /// <summary>Saves that wrote pipelines into the artifact store (diagnostics, tests).</summary>
    internal int StoredArchiveSaves => _recorder?.Saves ?? 0;

    /// <summary>The Metal work directories of the archives this device wrote, deleted when each archive was disposed (#1072; diagnostics, tests).</summary>
    internal ArchiveWorkDirectoryLog ArchiveWorkDirectories { get; } = new();

    /// <summary>Pipelines this device wrote into the artifact store (diagnostics, tests).</summary>
    internal int PipelinesStored => _recorder?.Stored ?? 0;

    /// <summary>Artifact store keys of the segments this device compiled (<see cref="StoredSegmentKey"/>; tests).</summary>
    internal ConcurrentQueue<string> StoredSegmentKeys { get; } = new();

    /// <summary>Cache keys of the kernels whose pipelines this device holds (tests).</summary>
    internal IReadOnlyCollection<string> PipelineKernelKeys => [.. _pipelines.Keys];

    /// <summary>Waits for the pending pipelines to be written into the artifact store's archive (tests); the device's disposal does it too.</summary>
    internal void FlushStoredArchive() => _archiveSaves?.Flush();

    /// <summary>Stored device code that was rejected (damaged, other GPU or OS build).</summary>
    internal int RejectedDeviceCode;

    /// <summary>Kernel libraries created from stored metallibs, without compiling their MSL (diagnostics, tests; #648).</summary>
    internal int LibrariesFromMetallibs;

    /// <summary>Stored metallibs Metal refused (the kernel's MSL was compiled instead).</summary>
    internal int RejectedMetallibs;

    /// <summary>Kernels the device's compilations needed, and of those the ones whose portable code came from a cache (<see cref="CodeStatistics"/>).</summary>
    private long _kernelsNeeded, _kernelsFromCache;

    /// <inheritdoc/>
    public DeviceCodeStatistics CodeStatistics => new(Interlocked.Read(ref _kernelsNeeded), Interlocked.Read(ref _kernelsFromCache), Volatile.Read(ref PipelinesCreated),
        Volatile.Read(ref PipelinesFromArchive), Volatile.Read(ref RejectedDeviceCode) + Volatile.Read(ref RejectedMetallibs),
        TimeSpan.FromSeconds((double)Interlocked.Read(ref PipelineTicks) / Stopwatch.Frequency));

    /// <summary>The wrapped ranges of each file mapping, by the mapping's start address (see <see cref="TryWrapMapping"/>).</summary>
    private readonly Dictionary<nint, List<MappingEntry>> _mappings = [];
    /// <summary>The early prefaults not yet awaited by a wrap, by the mapping's start address (<see cref="StartMappedWeightPrefetch"/>, guarded by <see cref="_mappings"/>).</summary>
    private readonly Dictionary<nint, MappedFileEarlyPrefault> _earlyPrefaults = [];
    private readonly long _budget;
    /// <summary>The caps of <see cref="DeviceOptions.MemoryLimits"/> and the environment (Metal memory is unified: no BAR window, no pinned staging).</summary>
    private readonly DeviceMemoryLimits _limits;
    private long _used;
    private bool _disposed;

    internal MetalDevice(MetalDeviceProperties properties, DeviceInfo info, DeviceOptions options)
    {
        Properties = properties;
        Info = info;
        Options = options;
        EnabledFeatures = DeviceFeatures.Effective(info.Features, options.DisabledFeatures);
        ArtifactStore = ArtifactStore.For(options);
        Code = new MetalCodeGenerator(properties.MaxSharedMemory, EnabledFeatures,
            options.ResolveSubmissionBudgetMs(info.SubmissionBudgetMs),
            options.ResolveConcurrentWorkgroups(info.ConcurrentWorkgroups), 0, properties.AppleFamily, properties.GpuCores, options.Storage);
        _kernelBinaries = !DeviceFeatures.DisabledByEnvironment.Contains(DeviceFeatures.KernelBinaries) && !options.DisabledFeatures.Contains(DeviceFeatures.KernelBinaries);
        ArtifactTargets = _kernelBinaries ? [Code.CreateCodeTarget(info.Provider), CreateArchiveTarget()] : [Code.CreateCodeTarget(info.Provider)];
        _limits = DeviceMemoryLimits.For(options);
        _budget = options.MemoryBudget ?? DeviceMemoryLimits.Apply(info.TotalMemory, _limits.DeviceMemory);
        Queue = ObjCRuntime.Send(properties.Handle, Selectors.NewCommandQueue);
        if (Queue == 0)
        {
            throw new InvalidOperationException($"Metal device {info.Name}: no command queue.");
        }

        Residency = MetalResidencySet.TryCreate(properties.Handle, Queue, out string? noResidencySet);
        NoResidencySetReason = noResidencySet;
    }

    internal MetalDeviceProperties Properties { get; }

    /// <summary>
    /// The retained <c>MTLCommandQueue</c> (command queues are thread-safe, so segments of different models share it), unless
    /// <c>SHARPLIGHT_MTL_QUEUE_PER_MODEL=1</c> gives each model a queue of its own (<see cref="AcquireQueue"/>).
    /// </summary>
    internal nint Queue { get; }

    /// <summary>The models' own command queues by model (<see cref="CompileOptions.SharedWeights"/>), with the segments using each.</summary>
    private readonly Dictionary<object, (nint Queue, int Segments)> _modelQueues = new(ReferenceEqualityComparer.Instance);

    /// <summary>
    /// The command queue for a segment of <paramref name="model"/>: <see cref="Queue"/>, or with <c>SHARPLIGHT_MTL_QUEUE_PER_MODEL=1</c> (#1424) one
    /// queue per model on the device, shared by all its graphs and segments, so a model's command buffers keep their commit order while those of
    /// different models do not wait for each other. On one queue the GPU starts a command buffer only after the ones committed before it: a TTS
    /// step (~4 ms) committed behind a language model's decode step (~35 ms) waits for the whole step; on queues of their own the GPU runs both at
    /// once. Models exchange data only through the host (a graph reading another graph's output waits for its pending work), so no order between
    /// their queues is needed. Off by default: on the Apple M6 (MiniCPM-o 4.5 speaking while its text is generated) the overlap slowed the
    /// language model's steps ~1.7x for the whole answer, and with the residency set attached to several queues a CPU load right after the answer
    /// intermittently found no host memory (docs/benchmarks/1424.md); the serving scheduler's hold for the first audio
    /// (<c>IHiddenStateSink.HoldsGeneration</c>) gets the voice's first audio as early on the one queue. Release with <see cref="ReleaseQueue"/>.
    /// </summary>
    /// <param name="model">The model (its <see cref="CompileOptions.SharedWeights"/>), or null for the default queue.</param>
    internal nint AcquireQueue(object? model)
    {
        if (model is null || !DiagnosticSwitches.QueuePerModel)
        {
            return Queue;
        }

        lock (_modelQueues)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_modelQueues.TryGetValue(model, out var entry))
            {
                _modelQueues[model] = (entry.Queue, entry.Segments + 1);
                return entry.Queue;
            }

            nint queue = ObjCRuntime.Send(Properties.Handle, Selectors.NewCommandQueue);
            if (queue == 0)
            {
                // Metal limits the queues per device; the default queue still works (in commit order with the other models).
                return Queue;
            }

            Residency?.Attach(queue);
            _modelQueues[model] = (queue, 1);
            return queue;
        }
    }

    /// <summary>Releases a queue of <see cref="AcquireQueue"/> (the model's own queue goes when its last segment releases it).</summary>
    /// <param name="model">The model passed to <see cref="AcquireQueue"/>.</param>
    /// <param name="queue">The queue it returned.</param>
    internal void ReleaseQueue(object? model, nint queue)
    {
        if (model is null || queue == Queue)
        {
            return;
        }

        lock (_modelQueues)
        {
            if (!_modelQueues.TryGetValue(model, out var entry) || entry.Queue != queue)
            {
                return;
            }

            if (entry.Segments > 1)
            {
                _modelQueues[model] = (entry.Queue, entry.Segments - 1);
                return;
            }

            _modelQueues.Remove(model);
            Residency?.Detach(queue);
            Foundation.Release(queue);
        }
    }

    /// <summary>The models' own command queues the device holds (tests).</summary>
    internal int ModelQueues
    {
        get
        {
            lock (_modelQueues)
            {
                return _modelQueues.Count;
            }
        }
    }

    /// <summary>
    /// The device's residency set (macOS 15+, attached to <see cref="Queue"/>) holding every buffer it allocates or wraps; null where
    /// residency sets are unavailable or off, and the segments then make their buffers resident with <c>useResources</c>.
    /// </summary>
    internal MetalResidencySet? Residency { get; }

    /// <summary>Why <see cref="Residency"/> is null (null when the device has a residency set).</summary>
    internal string? NoResidencySetReason { get; }

    /// <summary>Lowering and MSL generation for this device.</summary>
    internal MetalCodeGenerator Code { get; }

    public DeviceInfo Info { get; }

    public DeviceOptions Options { get; }

    /// <summary>Detected features minus the ones disabled for this device.</summary>
    public IReadOnlySet<string> EnabledFeatures { get; }

    /// <summary>
    /// Code tier: MSL kernels (<c>kernel/*</c>), content addressed. Binary tier (unless <see cref="DeviceFeatures.KernelBinaries"/> is
    /// disabled): the device stage's binary archive (<c>metal/binary_archive</c>), matched on GPU architecture, OS build and kernel ABI.
    /// </summary>
    public IReadOnlyList<ArtifactTarget> ArtifactTargets { get; }

    public ArtifactStore? ArtifactStore { get; }

    /// <inheritdoc />
    /// <remarks>
    /// The working-set budget (or <see cref="DeviceOptions.MemoryBudget"/>) less this process's GPU allocations, without the host bound of
    /// <see cref="GetMemoryInfo"/> (#801): the memory is unified, so the CPU fallback a smaller figure would move layers to draws on the same
    /// RAM. Shrinking the placement to the host's free pages would free nothing and only slow the model; macOS makes room by compressing or
    /// paging other processes' memory, as it did before the device was opened.
    /// </remarks>
    public long AvailableMemory => Math.Max(0, _budget - Usage());

    /// <summary>
    /// The largest buffer Metal creates (<c>maxBufferLength</c>, small on iOS devices) or <see cref="DeviceMemoryLimits.MaxAllocation"/>: larger
    /// weights are split into row ranges at placement (#758).
    /// </summary>
    public long LargestWeightBuffer => DeviceMemoryLimits.Apply(Properties.MaxBufferBytes > 0 ? Properties.MaxBufferBytes : long.MaxValue, _limits.MaxAllocation);

    /// <inheritdoc />
    public bool SharesWeights => true;

    /// <inheritdoc />
    /// <remarks>
    /// On unified memory this only matters when a model exceeds the GPU's working-set budget: the routed experts the placement leaves on the
    /// CPU get a streamed GPU compilation too, whose weights the CPU copies into memory the graph's streamed segments share (#313).
    /// </remarks>
    public bool StreamsWeights => true;

    /// <inheritdoc />
    /// <remarks>One: inputs and outputs are in shared storage, which the CPU writes and reads in place (no staging copy).</remarks>
    public int SharedSegmentIoCopies => 1;

    /// <summary>The submission budget in ms (0 = unlimited).</summary>
    public double SubmissionBudgetMs => Code.SubmissionBudgetMs;

    /// <summary>
    /// The working-set recommendation of the GPU as the total, the device's own allocations as the usage, and as available the smaller of the
    /// budget left and the host's free, inactive and purgeable pages (<c>MacMemory</c>, as <see cref="MetalProvider.QueryMemory"/> reports
    /// for a device that is not opened): other processes' memory is taken off, so the figures do not jump when the first model opens the
    /// device (#801). Placement uses <see cref="AvailableMemory"/>, which leaves out the host bound.
    /// </summary>
    public DeviceMemoryInfo GetMemoryInfo()
        => Memory(DeviceMemoryLimits.Apply(Info.TotalMemory, _limits.DeviceMemory), _budget, Interlocked.Read(ref _used), Usage(), Cpu.MacMemory.Available());

    /// <summary>What this process holds on the device: the larger of the device's own tally and Metal's <c>currentAllocatedSize</c>.</summary>
    private long Usage() => Math.Max(Interlocked.Read(ref _used), (long)ObjCRuntime.SendUInt64(Properties.Handle, Selectors.CurrentAllocatedSize));

    /// <summary>
    /// The figures of <see cref="GetMemoryInfo"/>: available = min(<paramref name="budget"/> − <paramref name="usage"/>, <paramref name="hostAvailable"/>),
    /// the budget set so that Budget − Usage gives it (as the CUDA device does with the driver's free memory). Exact when the host's figure is
    /// known; without it (null) the budget stays as configured and the figures are an estimate. With the host figure,
    /// <see cref="DeviceMemoryInfo.StableAvailable"/> is the budget less the usage (what <see cref="AvailableMemory"/> admits; #1263).
    /// </summary>
    /// <param name="total">The working set (capped by the device memory limit).</param>
    /// <param name="budget">The configured budget (<see cref="DeviceOptions.MemoryBudget"/>, else the capped working set).</param>
    /// <param name="ours">The bytes this device instance allocated.</param>
    /// <param name="usage">What this process holds on the device (at least <paramref name="ours"/>).</param>
    /// <param name="hostAvailable">The host's free, inactive and purgeable memory; null when unknown.</param>
    internal static DeviceMemoryInfo Memory(long total, long budget, long ours, long usage, long? hostAvailable)
    {
        if (hostAvailable is not { } host)
        {
            return new DeviceMemoryInfo(total, budget, usage, ours, false);
        }

        long available = Math.Max(0, Math.Min(budget - usage, host));
        return new DeviceMemoryInfo(total, usage + available, usage, ours, true) { StableAvailable = Math.Max(0, budget - usage) };
    }

    public OpSupport Supports(Node node) => GraphLowerer.Supports(node);

    public DeviceProfile CreateProfile()
    {
        var properties = new Dictionary<string, string>(Info.Capabilities)
        {
            ["registry_id"] = Properties.RegistryId.ToString("x", CultureInfo.InvariantCulture),
            ["os_version"] = Info.Driver,
        };
        return Code.CreateProfile(Info, properties);
    }

    /// <summary>
    /// State buffers per compiled graph (<see cref="CompileOptions.StateScope"/>): the first segment of the graph that uses a state allocates
    /// (and frees) its buffer, the later ones reuse it.
    /// </summary>
    internal System.Runtime.CompilerServices.ConditionalWeakTable<object, Dictionary<Models.StateDefinition, MetalBuffer>> SharedStates { get; } = new();

    /// <summary>
    /// Shared buffers per compiled graph (<see cref="CompileOptions.StateScope"/>) and key: the streamed weights
    /// (<see cref="CompileOptions.StreamWeights"/>) of the graph's streamed segments, by streamed-weight memory and weight ordinal.
    /// </summary>
    internal System.Runtime.CompilerServices.ConditionalWeakTable<object, Dictionary<string, SharedArena<MetalBuffer>>> SharedArenas { get; } = new();

    /// <summary>
    /// Committed, not yet waited for work per compiled graph (<see cref="CompileOptions.StateScope"/>; a segment without one has its own):
    /// the graph's segments run in order and share states, so each CPU access of their buffers waits for the graph's pending work.
    /// </summary>
    internal System.Runtime.CompilerServices.ConditionalWeakTable<object, MetalPendingWork> PendingWork { get; } = new();

    internal long PipelineTicks;
    internal int PipelinesCreated;

    /// <summary>
    /// Device features whose kernels are compiled again without them when Metal rejects one of their pipelines (see
    /// <see cref="Compile"/>): the 8x8 matrix kernels and the integer-dot matvecs, which have portable SIMT fallbacks.
    /// </summary>
    private static readonly string[] s_fallbackFeatures = [DeviceFeatures.MatrixF16Small, DeviceFeatures.IntDot];

    /// <inheritdoc />
    /// <remarks>
    /// When Metal fails to create a pipeline (after one retry, see <see cref="CreatePipeline"/>) and the segment used one of the
    /// optional matrix or integer-dot features, the segment is lowered again without them, so the portable SIMT kernels replace the
    /// failing ones (counted in <see cref="PipelineFallbacks"/>) instead of failing the model.
    /// </remarks>
    public ICompiledSegment Compile(GraphSegment segment, CompileOptions options)
    {
        try
        {
            return CompileProgram(segment, options);
        }
        catch (KernelCompilationException e) when (s_fallbackFeatures.Any(f => options.FeaturesFor(this).Contains(f)))
        {
            // Always reported: a fallback means a slower kernel and a kernel Metal rejects (CI logs show which).
            // A failure the InvalidSourceFor test hook caused is printed as an "injected fallback", which tools/xunit-run.py does not
            // report as an mtl-fallback warning (#1389: metal-unit-tests' deliberate gemm_sg failure looked like a real one on CI).
            int fallbacks = Interlocked.Increment(ref PipelineFallbacks);
            string kind = e.Message.StartsWith(InjectedFailurePrefix, StringComparison.Ordinal) ? "injected fallback" : "fallback";
            Console.Error.WriteLine($"[mtl] {kind} {fallbacks}, segment {segment.Index}: {e.Message.Split('\n')[0]}; compiling it again without {string.Join(", ", s_fallbackFeatures)}");

            return CompileProgram(segment, options.WithDisabledFeatures(s_fallbackFeatures));
        }
    }

    /// <summary>Segments compiled again without the optional features after a pipeline failure (diagnostics, tests).</summary>
    internal int PipelineFallbacks;

    /// <summary>
    /// Test hook: kernels for which pipeline creation gets deliberately invalid MSL, to exercise the retry and the fallback of
    /// <see cref="Compile"/> on a real Metal compiler error.
    /// </summary>
    internal Func<CompiledKernel, bool>? InvalidSourceFor { get; set; }

    /// <summary>Start of the message of a pipeline failure caused by <see cref="InvalidSourceFor"/>.</summary>
    internal const string InjectedFailurePrefix = "Invalid MSL injected by a test (InvalidSourceFor): ";

    /// <summary>
    /// Test hook: when it returns a value, each completed command buffer of the device is checked as if Metal had reported that
    /// <c>MTLCommandBufferStatus</c> and <c>MTLCommandBufferError</c>, so the failure path of a real execution can be exercised without
    /// faulting the GPU.
    /// </summary>
    internal Func<(ulong Status, ulong Code)?>? CommandBufferFailure { get; set; }

    private ICompiledSegment CompileProgram(GraphSegment segment, CompileOptions options)
    {
        var cache = options.CacheFor?.Invoke(this) ?? _ownArtifacts.For(this);
        EnsureArchive(cache);
        var program = Code.Lower(segment, this, options, cache, out var kernels);
        options.CancellationToken.ThrowIfCancellationRequested();
        ActivationArenaLimit.Check(program, segment.Index, options, LargestWeightBuffer, Info.Name);

        Interlocked.Add(ref _kernelsNeeded, kernels.Count);
        Interlocked.Add(ref _kernelsFromCache, kernels.Count(k => k.FromCache));
        // Slang keeps compiling in the background while the weights are copied; pipelines are created as the kernels complete.
        var compiling = new LoadProgressCounter(options.Progress, LoadStage.Compiling, kernels.Count, Info.Name, kernels.Count(k => k.FromCache));
        var deviceStage = new LoadProgressCounter(options.Progress, LoadStage.DeviceCompiling, kernels.Count, Info.Name);
        using var storedSegment = OpenStoredSegment(kernels);
        var pipelines = CreatePipelines(kernels, cache, storedSegment, compiling, deviceStage, options.CancellationToken);
        MetalSegment compiled;
        long segmentStart = Stopwatch.GetTimestamp();
        try
        {
            compiled = new MetalSegment(this, segment, program, options);
        }
        catch
        {
            WaitQuietly(pipelines);
            throw;
        }

        long segmentTicks = Stopwatch.GetTimestamp() - segmentStart;
        var waitTimer = Stopwatch.StartNew();
        try
        {
            pipelines.GetAwaiter().GetResult();
        }
        catch
        {
            compiled.Dispose();
            throw;
        }

        if (storedSegment?.TakeFunctions() is { } segmentFunctions && _recorder is { } recorder)
        {
            // A pipeline of the segment was not in its stored archive: write the archive again with all of them.
            recorder.Record(storedSegment.Key, segmentFunctions);
        }

        _archiveSaves?.Request();
        if (DiagnosticSwitches.TimingLog(options) is { } timingLog)
        {
            timingLog($"[load] kernels and pipelines segment {segment.Index}: waited {waitTimer.ElapsedMilliseconds} ms for {kernels.Count} kernels; slang {SlangCompiler.Statistics}; {PipelinesCreated} pipelines ({PipelinesFromArchive} from binary archives, {PipelinesFromStoredArchive} of them from the artifact store's, {LibrariesFromMetallibs} libraries from metallibs, {RejectedMetallibs} metallibs refused), {(double)PipelineTicks / Stopwatch.Frequency * 1000:F0} ms summed; segment built in {Stopwatch.GetElapsedTime(0, segmentTicks).TotalMilliseconds:F0} ms, stored archive opened in {Stopwatch.GetElapsedTime(0, _storedArchiveOpenTicks).TotalMilliseconds:F0} ms");
        }

        return compiled;
    }

    /// <summary>Creates the pipelines of <paramref name="kernels"/> in parallel on dedicated threads, waiting for kernels that are still compiling.</summary>
    /// <exception cref="KernelCompilationException">Slang rejected one of the kernels.</exception>
    // Threads of their own, not the thread pool: the bodies block until Slang / NVRTC deliver the kernel, which made the pool of a
    // hosting process grow to 150+ threads and starved its awaited work for seconds (#386).
    private Task CreatePipelines(IReadOnlyList<CompiledKernel> kernels, ICompilationCache? cache, StoredSegmentPipelines? stored, LoadProgressCounter compiling,
        LoadProgressCounter device, CancellationToken ct)
        => LoadThreads.ForEachAsync(kernels, Environment.ProcessorCount, kernel =>
        {
            kernel.Wait(ct);
            compiling.Add();
            Pipeline(kernel, cache, stored);
            device.Add();
        }, ct);

    private static void WaitQuietly(Task task)
    {
        try
        {
            task.GetAwaiter().GetResult();
        }
        catch (Exception)
        {
            // The caller is already failing; the pipeline error would only hide the original one.
        }
    }

    /// <summary>
    /// The pipeline of <paramref name="kernel"/>, created on first use (thread-safe); its library comes from the kernel's metallib in
    /// <paramref name="cache"/> when there is one (<see cref="MetalLibraries"/>), else from its MSL.
    /// </summary>
    /// <param name="kernel">The kernel.</param>
    /// <param name="cache">The model's code tier, for metallibs.</param>
    /// <param name="stored">The artifact store's archive of the segment being compiled, if any (<see cref="OpenStoredSegment"/>).</param>
    internal MetalPipeline Pipeline(CompiledKernel kernel, ICompilationCache? cache = null, StoredSegmentPipelines? stored = null)
        => _pipelines.GetOrAdd(kernel.CacheKey, _ => new Lazy<MetalPipeline>(() => CreatePipeline(kernel, cache, stored))).Value;

    private MetalPipeline CreatePipeline(CompiledKernel kernel, ICompilationCache? cache, StoredSegmentPipelines? segment)
    {
        long start = Stopwatch.GetTimestamp();
        var source = MetalKernelSource.Parse(kernel);
        if (DiagnosticSwitches.DumpSourceDirectory is { } dump)
        {
            Directory.CreateDirectory(dump);
            File.WriteAllText(Path.Combine(dump, $"{Path.GetFileNameWithoutExtension(kernel.Name)}_{kernel.EntryPoint}_{kernel.CacheKey[..12]}.metal"), source.Source);
        }

        ReadOnlyMemory<byte>? metallib = null;
        bool injected = InvalidSourceFor?.Invoke(kernel) == true;
        if (injected)
        {
            source = source.WithSource("kernel void broken( {");
        }
        else if (MetalLibraries.UsedAtLoad && cache is not null && cache.TryGet(MetalLibraries.KeyOf(kernel.CacheKey), out var stored) && !stored.IsEmpty)
        {
            metallib = stored;
        }

        using var pool = AutoreleasePool.Push();
        // Metal's compiler runs in a service process; after it crashes on one kernel, the next requests of the process can fail
        // until it has restarted, so a failed kernel is tried once more before the error counts.
        KernelCompilationException? failure = null;
        for (int attempt = 0; attempt < PipelineAttempts; attempt++)
        {
            if (attempt > 0)
            {
                Thread.Sleep(PipelineRetryDelayMs);
            }

            try
            {
                return CreatePipelineOnce(kernel, source, metallib, start, segment);
            }
            catch (KernelCompilationException e)
            {
                failure = e;
            }
        }

        throw injected ? new KernelCompilationException(InjectedFailurePrefix + failure!.Message) : failure!;
    }

    /// <summary>Attempts at creating one pipeline, and the pause before the second.</summary>
    private const int PipelineAttempts = 2;
    private const int PipelineRetryDelayMs = 250;

    private MetalPipeline CreatePipelineOnce(CompiledKernel kernel, MetalKernelSource source, ReadOnlyMemory<byte>? metallib, long start, StoredSegmentPipelines? segment)
    {
        var (library, function) = Function(source, metallib, $"{kernel.Name}:{kernel.EntryPoint} ({kernel.CacheKey})");
        try
        {
            nint state = _archive is { } archive ? FromArchive(archive, function) : 0;
            bool fromStore = false;
            bool fromSegment = false;
            if (state == 0 && segment?.Archive is { } segmentArchive)
            {
                state = FromArchive(segmentArchive, function);
                fromStore = fromSegment = state != 0;
            }

            if (state == 0 && _storedPipelines is { } stored)
            {
                state = FromStoredPipeline(stored, StoredPipelineKey(kernel.CacheKey), function);
                fromStore = state != 0;
            }

            bool fromArchive = state != 0;
            if (!fromArchive)
            {
                nint error = 0;
                state = ObjCRuntime.Send(Properties.Handle, Selectors.NewComputePipelineStateWithFunction, function, &error);
                if (state == 0)
                {
                    throw new KernelCompilationException($"Metal could not create the pipeline of {kernel.Name}:{kernel.EntryPoint}: {Foundation.ErrorText(error, "no pipeline")}");
                }
            }

            ulong maxThreads = ObjCRuntime.SendUInt64(state, Selectors.MaxTotalThreadsPerThreadgroup);
            if (source.Threads > maxThreads)
            {
                Foundation.Release(state);
                throw new KernelCompilationException($"Kernel {kernel.Name}:{kernel.EntryPoint} needs {source.Threads} threads per threadgroup; the pipeline allows {maxThreads}.");
            }

            Interlocked.Add(ref PipelineTicks, Stopwatch.GetTimestamp() - start);
            Interlocked.Increment(ref PipelinesCreated);
            if (fromArchive)
            {
                Interlocked.Increment(ref PipelinesFromArchive);
                if (fromStore)
                {
                    Interlocked.Increment(ref PipelinesFromStoredArchive);
                }
            }

            if (_recorder is not null && segment is not null)
            {
                // Part of the segment's archive in the store, written again when any of its pipelines was not in it.
                // A pipeline from the model's own archive does not make it worth writing; one compiled or found on its own does.
                segment.Add(Foundation.Retain(library), Foundation.Retain(function), missing: !fromArchive || (fromStore && !fromSegment));
            }
            else if (!fromArchive && _recorder is { } recorder)
            {
                // Compiled here: kept for the artifact store's archive, which the next process (or a new build of the host) loads.
                recorder.Record(StoredPipelineKey(kernel.CacheKey), Foundation.Retain(library), Foundation.Retain(function));
            }

            if (DiagnosticSwitches.Trace)
            {
                Console.Error.WriteLine($"[mtl] pipeline {kernel.Name}:{kernel.EntryPoint} {kernel.CacheKey[..12]} threads {source.ThreadsX}x{source.ThreadsY}x{source.ThreadsZ} (max {maxThreads}){(fromArchive ? " from the binary archive" : "")} in {Stopwatch.GetElapsedTime(start).TotalMilliseconds:F1} ms");
            }

            return new MetalPipeline(state, new MTLSize(source.ThreadsX, source.ThreadsY, source.ThreadsZ));
        }
        finally
        {
            Foundation.Release(function);
            Foundation.Release(library);
        }
    }

    /// <summary>
    /// The retained library and kernel function of a kernel: from <paramref name="metallib"/> when given and Metal accepts it (no source
    /// compile), else compiled from its MSL. A refused metallib is counted in <see cref="RejectedMetallibs"/>.
    /// </summary>
    /// <exception cref="KernelCompilationException">Metal rejected the source.</exception>
    private (nint Library, nint Function) Function(MetalKernelSource source, ReadOnlyMemory<byte>? metallib, string what)
    {
        if (metallib is { IsEmpty: false } data)
        {
            if (LoadMetallib(data.Span, source.Function) is { } loaded)
            {
                Interlocked.Increment(ref LibrariesFromMetallibs);
                return loaded;
            }

            if (Interlocked.Increment(ref RejectedMetallibs) == 1 || DiagnosticSwitches.Trace)
            {
                Console.Error.WriteLine($"[mtl] stored metallib of {what} refused; compiling its MSL");
            }
        }

        return CompileFunction(source, what);
    }

    /// <summary>The retained library and function <paramref name="function"/> of a metallib, or null when Metal refuses it.</summary>
    private (nint Library, nint Function)? LoadMetallib(ReadOnlySpan<byte> metallib, string function)
    {
        using var pool = AutoreleasePool.Push();
        nint data = LibSystem.DispatchData(metallib);
        if (data == 0)
        {
            return null;
        }

        nint library;
        try
        {
            nint error = 0;
            library = ObjCRuntime.Send(Properties.Handle, Selectors.NewLibraryWithData, data, &error);
        }
        finally
        {
            LibSystem.DispatchRelease(data);
        }

        if (library == 0)
        {
            return null;
        }

        nint kernel = ObjCRuntime.Send(library, Selectors.NewFunctionWithName, Foundation.String(function));
        if (kernel == 0)
        {
            Foundation.Release(library);
            return null;
        }

        return (library, kernel);
    }

    /// <summary>Compiles the MSL of a kernel (fast math off; language version 4.0 for tensor operations) and returns the retained library and kernel function.</summary>
    /// <exception cref="KernelCompilationException">Metal rejected the source.</exception>
    private (nint Library, nint Function) CompileFunction(MetalKernelSource source, string what)
    {
        using var pool = AutoreleasePool.Push();
        nint options = Foundation.New("MTLCompileOptions");
        try
        {
            ObjCRuntime.SendVoidBool(options, Selectors.SetFastMathEnabled, DiagnosticSwitches.FastMath ? (byte)1 : (byte)0);
            MetalTensorOps.Configure(options, source.Source);
            nint error = 0;
            nint library = ObjCRuntime.Send(Properties.Handle, Selectors.NewLibraryWithSource, Foundation.String(source.Source), options, &error);
            if (library == 0)
            {
                throw new KernelCompilationException($"Metal rejected kernel {what}: {Foundation.ErrorText(error, "no library")}");
            }

            nint function = ObjCRuntime.Send(library, Selectors.NewFunctionWithName, Foundation.String(source.Function));
            if (function == 0)
            {
                Foundation.Release(library);
                throw new KernelCompilationException($"Kernel {what}: no function {source.Function} in the compiled library.");
            }

            return (library, function);
        }
        finally
        {
            Foundation.Release(options);
        }
    }

    /// <summary>
    /// The artifact store's archive of the segment whose kernels are <paramref name="kernels"/> (<see cref="StoredSegmentKey"/>), opened
    /// for lookups (its archive is null when nothing is stored, or Metal refused it: counted in <see cref="RejectedDeviceCode"/> and deleted),
    /// or null without the store.
    /// </summary>
    private StoredSegmentPipelines? OpenStoredSegment(IReadOnlyList<CompiledKernel> kernels)
    {
        if (_storedPipelines is not { } store || kernels.Count == 0)
        {
            return null;
        }

        string key = StoredSegmentKey(kernels.Select(k => k.CacheKey));
        StoredSegmentKeys.Enqueue(key);
        MetalBinaryArchive? archive = null;
        try
        {
            if (store.TryGet(key, out var data) && !data.IsEmpty)
            {
                archive = MetalBinaryArchive.Load(Properties.Handle, data.Span, Options.Storage);
                if (archive is null)
                {
                    Interlocked.Increment(ref RejectedDeviceCode);
                    store.Remove(key);
                }
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // The store is only an accelerator: look up the single pipelines, else compile.
        }

        return new StoredSegmentPipelines(key, archive);
    }

    /// <summary>
    /// The pipeline of <paramref name="function"/> from its archive in the artifact store (<paramref name="key"/>), or 0 when there is
    /// none or it does not hold the function. An archive Metal refuses (damaged) is counted in <see cref="RejectedDeviceCode"/> and deleted.
    /// The archive is released right after the lookup: the pipeline does not need it.
    /// </summary>
    private nint FromStoredPipeline(FileCompilationCache store, string key, nint function)
    {
        try
        {
            if (!store.TryGet(key, out var data) || data.IsEmpty)
            {
                return 0;
            }

            using var archive = MetalBinaryArchive.Load(Properties.Handle, data.Span, Options.Storage);
            if (archive is null)
            {
                Interlocked.Increment(ref RejectedDeviceCode);
                store.Remove(key);
                return 0;
            }

            return FromArchive(archive, function);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // The store is only an accelerator (an unwritable cache folder, a full disk): compile instead.
            return 0;
        }
    }

    /// <summary>The pipeline of <paramref name="function"/> from the device stage's archive, or 0 when the archive does not have it.</summary>
    private nint FromArchive(MetalBinaryArchive archive, nint function)
    {
        using var pool = AutoreleasePool.Push();
        nint descriptor = Foundation.New("MTLComputePipelineDescriptor");
        try
        {
            ObjCRuntime.SendVoid(descriptor, Selectors.SetComputeFunction, function);
            ObjCRuntime.SendVoid(descriptor, Selectors.SetBinaryArchives, Foundation.ArrayOf(archive.Handle));
            nint error = 0;
            return ObjCRuntime.Send(Properties.Handle, Selectors.NewComputePipelineStateWithDescriptor, descriptor, MetalConstants.FailOnBinaryArchiveMiss, null, &error);
        }
        finally
        {
            Foundation.Release(descriptor);
        }
    }

    /// <summary>
    /// Loads the binary archive of the model-level cache (the device stage, <see cref="BinaryArchiveKey"/>) once per device, and on the
    /// first compile the device's archive in the artifact store (<see cref="OpenStoredArchive"/>), unless
    /// <see cref="DeviceFeatures.KernelBinaries"/> is disabled. A damaged or foreign archive is counted in
    /// <see cref="RejectedDeviceCode"/> and ignored (pipelines then compile from MSL); one in the store is also deleted.
    /// </summary>
    private void EnsureArchive(ICompilationCache? cache)
    {
        if (!_kernelBinaries)
        {
            return;
        }

        lock (_archiveLock)
        {
            if (!_storeOpened)
            {
                _storeOpened = true;
                long openStart = Stopwatch.GetTimestamp();
                OpenStoredArchive();
                _storedArchiveOpenTicks = Stopwatch.GetTimestamp() - openStart;
            }

            if (cache is null || _archive is not null || !cache.TryGet(BinaryArchiveKey, out var data) || data.IsEmpty)
            {
                return;
            }

            _archive = MetalBinaryArchive.Load(Properties.Handle, data.Span, Options.Storage);
            if (_archive is null)
            {
                Interlocked.Increment(ref RejectedDeviceCode);
            }
        }
    }

    /// <summary>
    /// This device's pipelines in the artifact store (#655, #683): the same target as the device stage a package stores
    /// (<see cref="ArchiveTargetOf"/>: GPU architecture, OS build, kernel ABI), so models loaded from GGUF files or built in code, which
    /// have no package, get their GPU code from there after the first load. Each pipeline is an archive of its own under its kernel's key
    /// (<see cref="StoredPipelineKey"/>); the recorder writes the pipelines this device compiles (<see cref="PipelineArchiveRecorder"/>,
    /// saved by <see cref="ArchiveSaveSchedule"/>). The single shared archive of #655 (<see cref="BinaryArchiveKey"/> in this set) is
    /// deleted: it grew with every model used on the device, and Metal's cost of opening it with it. Off without an artifact store or with
    /// <c>SHARPLIGHT_MTL_ARCHIVE_STORE=0</c>.
    /// </summary>
    private void OpenStoredArchive()
    {
        if (!DiagnosticSwitches.StoreArchive || ArtifactStore is not { } artifactStore)
        {
            return;
        }

        try
        {
            var store = artifactStore.EntriesFor(CreateArchiveTarget());
            store.Remove(BinaryArchiveKey);
            var recorder = new PipelineArchiveRecorder(store, () => MetalBinaryArchive.CreateEmpty(Properties.Handle, Options.Storage, ArchiveWorkDirectories), Foundation.Release);
            _archiveSaves = new ArchiveSaveSchedule(() => recorder.HasPending, recorder.Save);
            _recorder = recorder;
            _storedPipelines = store;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // The store is only an accelerator: an unwritable cache folder leaves pipelines to Metal's own cache.
        }
    }

    /// <summary>
    /// Stores the device stage of <paramref name="portable"/> in this device's pipelines in the artifact store (#663, prepare without
    /// serving): creates the pipeline of each kernel not stored yet, records it like a pipeline compiled at load
    /// (<see cref="PipelineArchiveRecorder"/>, one archive per pipeline) and saves at once. Without the store (no artifact store,
    /// <c>SHARPLIGHT_MTL_ARCHIVE_STORE=0</c> or kernel binaries off) the pipelines only fill Metal's own compiler cache.
    /// </summary>
    internal DeviceCodeStorage StoreDeviceCode(PortableCodeSet portable, IProgress<LoadProgress>? progress, CancellationToken cancellationToken)
    {
        var kernels = portable.Entries.Where(e => e.Key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal)).OrderBy(e => e.Key, StringComparer.Ordinal).ToList();
        if (kernels.Count == 0)
        {
            return new DeviceCodeStorage(0, 0, 0);
        }

        EnsureArchive(null);
        var counter = new LoadProgressCounter(progress, LoadStage.DeviceCompiling, kernels.Count, Info.Name);
        LoadThreads.ForEachAsync(Enumerable.Range(0, kernels.Count).ToList(), Environment.ProcessorCount, i =>
        {
            var (key, code) = kernels[i];
            var kernel = new CompiledKernel(key, "main", ShaderTarget.Metal, code.ToArray(), key[SlangCompiler.KernelKeyPrefix.Length..]);
            string storedKey = StoredPipelineKey(kernel.CacheKey);
            if (_storedPipelines is { } stored && stored.TryGet(storedKey, out var existing) && !existing.IsEmpty)
            {
                // Stored by an earlier load or prepare.
                counter.Add();
                return;
            }

            ReadOnlyMemory<byte>? metallib = MetalLibraries.Find(portable, key);
            using var pool = AutoreleasePool.Push();
            var (library, function) = Function(MetalKernelSource.Parse(kernel), metallib, key);
            nint error = 0;
            Foundation.Release(ObjCRuntime.Send(Properties.Handle, Selectors.NewComputePipelineStateWithFunction, function, &error));
            if (_recorder is { } recorder)
            {
                recorder.Record(storedKey, library, function);
            }
            else
            {
                Foundation.Release(function);
                Foundation.Release(library);
            }

            counter.Add();
        }, cancellationToken).GetAwaiter().GetResult();
        cancellationToken.ThrowIfCancellationRequested();
        FlushStoredArchive();
        counter.Complete();
        return new DeviceCodeStorage(kernels.Count, null, 0);
    }

    /// <summary>
    /// The device stage: one binary archive with the pipeline of every kernel of <paramref name="portable"/>, compiled for this GPU
    /// architecture and OS build (<see cref="MetalProvider.CompileDeviceSpecificAsync"/>). The libraries (from the kernels' metallibs where
    /// <paramref name="portable"/> has them, else from MSL) and their pipelines are compiled on all cores first, which leaves the
    /// pipelines in Metal's compiler cache; the archive (not thread-safe) then takes them one by one.
    /// </summary>
    internal DeviceCodeSet CompileDeviceCode(PortableCodeSet portable, CancellationToken cancellationToken)
    {
        var kernels = portable.Entries.Where(e => e.Key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal)).OrderBy(e => e.Key, StringComparer.Ordinal).ToList();
        if (kernels.Count == 0 || !_kernelBinaries)
        {
            return DeviceCodeSet.Empty(Info.Provider, Info.Name);
        }

        var functions = new (nint Library, nint Function)[kernels.Count];
        try
        {
            LoadThreads.ForEachAsync(Enumerable.Range(0, kernels.Count).ToList(), Environment.ProcessorCount, i =>
            {
                var (key, code) = kernels[i];
                var kernel = new CompiledKernel(key, "main", ShaderTarget.Metal, code.ToArray(), key[SlangCompiler.KernelKeyPrefix.Length..]);
                ReadOnlyMemory<byte>? metallib = MetalLibraries.Find(portable, key);
                using var pool = AutoreleasePool.Push();
                functions[i] = Function(MetalKernelSource.Parse(kernel), metallib, key);
                // The pipeline itself is thrown away: creating it fills Metal's compiler cache, from which the archive below takes it.
                nint error = 0;
                Foundation.Release(ObjCRuntime.Send(Properties.Handle, Selectors.NewComputePipelineStateWithFunction, functions[i].Function, &error));
            }, cancellationToken).GetAwaiter().GetResult();
            cancellationToken.ThrowIfCancellationRequested();

            using var archive = MetalBinaryArchive.CreateEmpty(Properties.Handle, Options.Storage, ArchiveWorkDirectories);
            foreach (var (_, function) in functions)
            {
                cancellationToken.ThrowIfCancellationRequested();
                archive.Add(function);
            }

            var target = ArtifactTargets.Single(t => t.Kind == BinaryArchiveKind);
            return new DeviceCodeSet(Info.Provider, Info.Name, target.Descriptor,
                new Dictionary<string, ReadOnlyMemory<byte>> { [BinaryArchiveKey] = archive.Serialize() });
        }
        finally
        {
            foreach (var (library, function) in functions)
            {
                Foundation.Release(function);
                Foundation.Release(library);
            }
        }
    }

    /// <summary>
    /// The binary tier: the device stage's archive, valid for the GPU architecture and OS build it was compiled on (see
    /// <see cref="ArchiveTargetOf"/>).
    /// </summary>
    private ArtifactTarget CreateArchiveTarget() => ArchiveTargetOf(Info, Properties.Architecture);

    /// <summary>
    /// The archive's target for <paramref name="info"/>: matched on the GPU architecture (<see cref="ArtifactDescriptorKeys.Device"/>), the
    /// OS version with its build (<see cref="ArtifactDescriptorKeys.Driver"/>) and the kernel ABI.
    /// </summary>
    /// <remarks>
    /// Device identity: an archive holds machine code of one GPU architecture (<c>MTLDevice.architecture</c>, e.g. <c>applegpu_g13s</c> for
    /// the M1 Pro, <c>applegpu_g13c</c> for the M1 Max). The GPU family (Apple7 for every M1 and the A14) is too coarse: its members run
    /// different binaries, so a family-keyed archive would be consulted and miss on most of them. The architecture is exactly the
    /// class whose binaries are interchangeable; before macOS 14, which does not report it, the GPU name (one name per chip, e.g.
    /// "Apple M1 Pro") stands in for it. Driver: Metal's compiler ships with the OS and can change with any build, also a Rapid Security
    /// Response that keeps the version number, so the build (<c>kern.osversion</c>) is part of the key, not only the version.
    /// </remarks>
    internal static ArtifactTarget ArchiveTargetOf(DeviceInfo info, string? architecture) => new(
        new Dictionary<string, string>
        {
            [ArtifactDescriptorKeys.Provider] = info.Provider,
            [ArtifactDescriptorKeys.Tier] = ArtifactTiers.Binary,
            [ArtifactDescriptorKeys.Kind] = BinaryArchiveKind,
            [ArtifactDescriptorKeys.Device] = string.IsNullOrEmpty(architecture) ? info.Name : architecture,
            [ArtifactDescriptorKeys.DeviceName] = info.Name,
            [ArtifactDescriptorKeys.Driver] = info.Driver,
            [ArtifactDescriptorKeys.KernelAbi] = KernelAbiVersion,
        },
        [ArtifactDescriptorKeys.Device, ArtifactDescriptorKeys.Driver, ArtifactDescriptorKeys.KernelAbi],
        [BinaryArchiveKey]);

    /// <summary>Allocates a zero-filled shared buffer of at least 16 bytes.</summary>
    /// <param name="bytes">The size.</param>
    /// <param name="purpose">What the buffer holds, for the error message.</param>
    /// <exception cref="DeviceOutOfMemoryException">
    /// Metal could not allocate the buffer, it exceeds the device's largest buffer (or <see cref="DeviceMemoryLimits.MaxAllocation"/>), or
    /// it would exceed <see cref="DeviceMemoryLimits.DeviceMemory"/>.
    /// </exception>
    internal MetalBuffer Allocate(long bytes, string? purpose = null)
    {
        long size = Math.Max(16, bytes);
        long largest = LargestWeightBuffer;
        string details = $"Device: {Info.TotalMemory / 1048576} MiB, Sharplight {Interlocked.Read(ref _used) / 1048576} MiB, largest buffer {largest / 1048576} MiB."
            + (_limits.IsEmpty ? "" : $" Limits: {_limits}.");
        if (size > largest)
        {
            throw new DeviceOutOfMemoryException(Info.Name, purpose ?? "a buffer", size, "The buffer exceeds the device's largest buffer. " + details);
        }

        if (_limits.DeviceMemory is { } cap && Interlocked.Read(ref _used) + size > cap)
        {
            throw new DeviceOutOfMemoryException(Info.Name, purpose ?? "a buffer", size, "The device memory limit is reached. " + details);
        }

        nint handle = ObjCRuntime.Send(Properties.Handle, Selectors.NewBufferWithLength, (nuint)size, MetalConstants.SharedUntracked);
        if (handle == 0)
        {
            throw new DeviceOutOfMemoryException(Info.Name, purpose ?? "a buffer", size, details);
        }

        Interlocked.Add(ref _used, size);
        Residency?.Add(handle, size);
        return new MetalBuffer(handle, size);
    }

    /// <summary>
    /// A view of <paramref name="bytes"/> at <paramref name="pointer"/> inside the file mapping [<paramref name="mappingBase"/>,
    /// + <paramref name="mappingLength"/>), in a wrapped range of the mapping (one <c>newBufferWithBytesNoCopy</c> per range, shared by
    /// every weight in it, reference counted): an existing range that holds the weight, else the pages of <paramref name="rangeStart"/>,
    /// + <paramref name="rangeBytes"/> (the run of in-place weights the weight belongs to, <see cref="MappedWeightRuns"/>). Only the ranges
    /// kernels read are wrapped, since a wrapped range is wired while resident (#940). The first wrap of a mapping brings the whole mapping
    /// in first (<see cref="MappedFilePrefault"/>; the copies of its other weights read it too), so that wrapping does not fault pages in one
    /// by one. Returns null when Metal refuses the memory (the caller copies instead).
    /// </summary>
    /// <param name="pointer">The weight's first byte.</param>
    /// <param name="bytes">The weight's size.</param>
    /// <param name="mappingBase">The mapping's first byte.</param>
    /// <param name="mappingLength">The mapping's size.</param>
    /// <param name="rangeStart">The first byte of the range to wrap when no wrapped range holds the weight.</param>
    /// <param name="rangeBytes">The size of that range.</param>
    /// <param name="path">The mapped file, when known: the prefault then reads it with large file reads (#932).</param>
    /// <param name="mappingFileOffset">Offset of <paramref name="mappingBase"/> in <paramref name="path"/>.</param>
    /// <param name="lockRanges">
    /// The ranges of the mapping the caller will wrap (sorted by start), or null: when this call prefaults the mapping and the device has a
    /// residency set, the prefault keeps them locked in memory (#1052, <see cref="MappedFilePrefault"/>) until the caller has committed the
    /// residency set (<see cref="MetalResidencySet.CommitPending"/>) and passed <paramref name="locked"/> to <see cref="MappedFilePrefault.Unlock"/>.
    /// </param>
    /// <param name="locked">Receives the locked ranges.</param>
    internal MetalBuffer? TryWrapMapping(nint pointer, long bytes, nint mappingBase, long mappingLength, nint rangeStart, long rangeBytes,
        string? path = null, long mappingFileOffset = 0, IReadOnlyList<(nint Start, long Bytes)>? lockRanges = null,
        List<(nint Start, long Bytes)>? locked = null)
    {
        lock (_mappings)
        {
            var timer = Stopwatch.StartNew();
            double prefaultMs = 0;
            bool read = false;
            string early = "";
            if (!_mappings.TryGetValue(mappingBase, out var ranges))
            {
                if (_earlyPrefaults.Remove(mappingBase, out var started))
                {
                    // Started at compile start (#936): wait for it and take its locks over; the run below then mostly touches cached pieces.
                    early = ", " + started.Wait().Description;
                    if (started.TakeLocks(Residency is null ? null : locked))
                    {
                        lockRanges = null;
                    }
                }

                timer.Restart();
                read = MappedFilePrefault.Run((byte*)mappingBase, mappingLength, path, mappingFileOffset, Environment.SystemPageSize,
                    Residency is null ? null : lockRanges, locked);
                prefaultMs = timer.Elapsed.TotalMilliseconds;
                _mappings[mappingBase] = ranges = [];
            }

            var entry = ranges.Find(r => r.Start <= pointer && pointer + bytes <= r.End);
            if (entry is null)
            {
                long page = Environment.SystemPageSize;
                long mappingEnd = (mappingBase + mappingLength + page - 1) & ~(page - 1);
                long start = Math.Max(Math.Min(rangeStart, pointer), mappingBase) & ~(page - 1);
                long end = Math.Min((Math.Max(rangeStart + rangeBytes, pointer + bytes) + page - 1) & ~(page - 1), mappingEnd);
                if (end - start > LargestWeightBuffer)
                {
                    // One buffer: never above the largest Metal creates or the configured limit (#766); the caller copies the weight instead.
                    if (ranges.Count == 0)
                    {
                        _mappings.Remove(mappingBase);
                    }

                    return null;
                }

                nint handle = ObjCRuntime.Send(Properties.Handle, Selectors.NewBufferWithBytesNoCopy, (void*)start, (nuint)(end - start), MetalConstants.SharedUntracked, 0);
                if (DiagnosticSwitches.LoadTiming)
                {
                    string lockedText = locked is null ? "" : $"{locked.Sum(r => r.Bytes) / 1e9:F2} GB locked, ";
                    string prefault = ranges.Count > 0 || prefaultMs == 0 ? "" : $", prefault {prefaultMs:F0} ms ({(read ? "file reads" : "page touches")}, "
                        + $"{lockedText}{mappingLength / 1e3 / Math.Max(prefaultMs, 1e-3):F0} MB/s{early})";
                    Console.Error.WriteLine($"[load] mapping range wrapped: {(end - start) / 1e6:F1} MB at {start - mappingBase} of {mappingLength / 1e9:F2} GB{prefault}, "
                        + $"wrap {timer.Elapsed.TotalMilliseconds - prefaultMs:F1} ms");
                }

                if (handle == 0)
                {
                    if (ranges.Count == 0)
                    {
                        _mappings.Remove(mappingBase);
                    }

                    return null;
                }

                Residency?.Add(handle, end - start);
                entry = new MappingEntry(handle, (nint)start, (nint)end);
                ranges.Add(entry);
            }

            entry.References++;
            return new MetalBuffer(entry.Handle, bytes, pointer - entry.Start, wrapsHostMemory: true, mapping: mappingBase);
        }
    }

    /// <inheritdoc />
    /// <remarks>
    /// One <see cref="MappedFileEarlyPrefault"/> per mapping that holds a weight Metal may use in place and that no wrap or earlier prefault
    /// covers yet, locking the weights' ranges with a residency set; <see cref="TryWrapMapping"/> waits for it and takes the locks over.
    /// Off with <c>SHARPLIGHT_MTL_NO_COPY=0</c> or <c>SHARPLIGHT_MTL_PREFAULT_EARLY=0</c>, and skipped when the mappings' pages not in memory
    /// do not fit the host's free memory less a reserve (<see cref="MappedWeightWarmup.ReserveBytes"/>): it locks every weight, also those
    /// that end up copied, and holds them longer than the wrap's prefault, which then reads and locks only the wrapped runs as before (#1052).
    /// </remarks>
    public IDisposable? StartMappedWeightPrefetch(IReadOnlyCollection<WeightInfo> weights, CompileOptions options)
    {
        if (!DiagnosticSwitches.NoCopyWeights || !DiagnosticSwitches.PrefaultEarly)
        {
            return null;
        }

        var mappings = new Dictionary<nint, (long Length, string? Path, long FileOffset)>();
        var weightRanges = new Dictionary<nint, List<(nint Start, long Bytes)>>();
        foreach (var w in weights)
        {
            if (w.Source?.TryGetPointer() is not { } pointer || pointer == 0 || !w.Source.TryGetMapping(out nint mappingBase, out long mappingLength))
            {
                continue;
            }

            string? path = null;
            long mappingFileOffset = 0;
            if (w.Source.TryGetFileRange(out string filePath, out long fileOffset) && fileOffset - (pointer - mappingBase) >= 0)
            {
                path = filePath;
                mappingFileOffset = fileOffset - (pointer - mappingBase);
            }

            if (!mappings.TryGetValue(mappingBase, out var known) || known.Path is null)
            {
                mappings[mappingBase] = (mappingLength, path, mappingFileOffset);
            }

            if (!weightRanges.TryGetValue(mappingBase, out var ranges))
            {
                weightRanges[mappingBase] = ranges = [];
            }

            ranges.Add((pointer, w.ByteSize));
        }

        var timingLog = DiagnosticSwitches.TimingLog(options);
        long page = Environment.SystemPageSize;
        long needed = mappings.Sum(m => m.Value.Length - MappedFileReads.ResidentBytes((byte*)m.Key, m.Value.Length, page));
        long reserve = MappedWeightWarmup.ReserveBytes(Info.TotalMemory, macOS: true);
        if (needed > 0 && Cpu.MacMemory.Available() is { } free && needed + reserve > free)
        {
            timingLog?.Invoke($"[load] early prefault skipped: {needed >> 20} MB not in memory + {reserve >> 20} MB reserve > {free >> 20} MB free");
            return null;
        }

        var started = new List<MappedFileEarlyPrefault>();
        lock (_mappings)
        {
            foreach (var (mappingBase, (length, path, fileOffset)) in mappings)
            {
                if (_mappings.ContainsKey(mappingBase) || _earlyPrefaults.ContainsKey(mappingBase))
                {
                    continue;
                }

                var lockRanges = Residency is not null ? MappedFileEarlyPrefault.LockRanges(weightRanges[mappingBase]) : null;
                var prefault = new MappedFileEarlyPrefault(mappingBase, length, path, fileOffset, lockRanges, options.CancellationToken);
                _earlyPrefaults[mappingBase] = prefault;
                started.Add(prefault);
            }
        }

        return started.Count == 0 ? null : new EarlyPrefaults(this, started);
    }

    /// <summary>
    /// Unlocks the pages of <paramref name="ranges"/> (the mapped sources of weights a segment copies) that the early prefaults of their
    /// mappings still hold (#1307); waits for those prefaults' reads first, so that they lock nothing there afterwards. Returns the bytes
    /// unlocked.
    /// </summary>
    /// <param name="ranges">The sources' first bytes and sizes, by mapping.</param>
    internal long UnlockEarlyPrefaults(IReadOnlyDictionary<nint, List<(nint Start, long Bytes)>> ranges)
    {
        var prefaults = new List<(MappedFileEarlyPrefault Prefault, List<(nint Start, long Bytes)> Ranges)>();
        lock (_mappings)
        {
            foreach (var (mappingBase, mappingRanges) in ranges)
            {
                if (_earlyPrefaults.TryGetValue(mappingBase, out var prefault))
                {
                    prefaults.Add((prefault, mappingRanges));
                }
            }
        }

        return prefaults.Sum(p => p.Prefault.UnlockInside(p.Ranges));
    }

    /// <summary>Stops <paramref name="prefaults"/> and forgets those no wrap awaited.</summary>
    private void StopEarlyPrefaults(List<MappedFileEarlyPrefault> prefaults)
    {
        lock (_mappings)
        {
            foreach (var p in prefaults)
            {
                if (_earlyPrefaults.TryGetValue(p.MappingBase, out var current) && current == p)
                {
                    _earlyPrefaults.Remove(p.MappingBase);
                }
            }
        }

        foreach (var p in prefaults)
        {
            p.Stop();
        }
    }

    /// <summary>The handle <see cref="StartMappedWeightPrefetch"/> returns.</summary>
    private sealed class EarlyPrefaults(MetalDevice device, List<MappedFileEarlyPrefault> prefaults) : IDisposable
    {
        private int _disposed;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) == 0)
            {
                device.StopEarlyPrefaults(prefaults);
            }
        }
    }

    /// <summary>Bytes of the model file mappings wrapped by this device now (<see cref="TryWrapMapping"/>), as their pages are wired while resident.</summary>
    internal long WrappedMappingBytes
    {
        get
        {
            lock (_mappings)
            {
                return _mappings.Values.Sum(ranges => ranges.Sum(r => (long)(r.End - r.Start)));
            }
        }
    }

    internal void Free(MetalBuffer buffer)
    {
        if (buffer.Handle == 0)
        {
            return;
        }

        if (buffer.Mapping != 0)
        {
            lock (_mappings)
            {
                var ranges = _mappings[buffer.Mapping];
                var entry = ranges.Find(r => r.Handle == buffer.Handle)!;
                if (--entry.References == 0)
                {
                    Residency?.Remove(entry.Handle, entry.End - entry.Start);
                    Foundation.Release(entry.Handle);
                    ranges.Remove(entry);
                    if (ranges.Count == 0)
                    {
                        _mappings.Remove(buffer.Mapping);
                    }
                }
            }

            return;
        }

        if (!buffer.WrapsHostMemory)
        {
            Interlocked.Add(ref _used, -buffer.Bytes);
        }

        Residency?.Remove(buffer.Handle, Math.Max(16, buffer.Bytes));
        buffer.Release();
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        List<MappedFileEarlyPrefault> early;
        lock (_mappings)
        {
            early = [.. _earlyPrefaults.Values];
            _earlyPrefaults.Clear();
        }

        foreach (var p in early)
        {
            p.Stop();
        }

        foreach (var pipeline in _pipelines.Values)
        {
            if (pipeline.IsValueCreated)
            {
                Foundation.Release(pipeline.Value.Handle);
            }
        }

        _pipelines.Clear();
        // The last save of the artifact store's archive, then the functions it kept.
        _archiveSaves?.Dispose();
        _recorder?.Dispose();
        _archive?.Dispose();
        lock (_modelQueues)
        {
            foreach (var (queue, _) in _modelQueues.Values)
            {
                Residency?.Detach(queue);
                Foundation.Release(queue);
            }

            _modelQueues.Clear();
        }

        Residency?.Dispose();
        Foundation.Release(Queue);
        if (DiagnosticSwitches.LoadTiming)
        {
            // What a closed device still holds (#809): Metal frees released buffers' memory asynchronously, so the process footprint lags.
            int mappings;
            lock (_mappings)
            {
                mappings = _mappings.Values.Sum(ranges => ranges.Count);
            }

            Console.Error.WriteLine($"[mtl] device closed: {Interlocked.Read(ref _used) >> 20} MiB of buffers not freed, {mappings} wrapped mapping ranges, "
                + $"currentAllocatedSize {(long)ObjCRuntime.SendUInt64(Properties.Handle, Selectors.CurrentAllocatedSize) >> 20} MiB");
        }
    }
}
