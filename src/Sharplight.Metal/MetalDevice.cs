using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using Sharplight.Graph;
using Sharplight.Metal.Interop;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;

namespace Sharplight.Metal;

/// <summary>An opened Metal device: the GPU's command queue, buffers and compute pipelines.</summary>
internal sealed unsafe class MetalDevice : IComputeDevice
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
    /// <summary>The device's archive from the artifact store (#655), consulted after <see cref="_archive"/>.</summary>
    private MetalBinaryArchive? _storedArchive;
    /// <summary>Records the pipelines this device compiles into the store's archive, and when (null without a store).</summary>
    private PipelineArchiveRecorder? _recorder;
    private ArchiveSaveSchedule? _archiveSaves;

    /// <summary>
    /// Largest archive that is stored in the artifact store. The store's archive accumulates the pipelines of every model used on the
    /// device; past this size it is deleted, so that it is rebuilt from the pipelines in actual use.
    /// </summary>
    private const long MaxStoredArchiveBytes = 512L * 1024 * 1024;

    /// <summary>Pipelines taken from a binary archive, the model's or the artifact store's (diagnostics, tests).</summary>
    internal int PipelinesFromArchive;

    /// <summary>Pipelines of <see cref="PipelinesFromArchive"/> taken from the artifact store's archive (diagnostics, tests; #655).</summary>
    internal int PipelinesFromStoredArchive;

    /// <summary>Saves of the artifact store's archive that wrote it (diagnostics, tests).</summary>
    internal int StoredArchiveSaves => _recorder?.Saves ?? 0;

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

    /// <summary>Wrapped file mappings by start address (see <see cref="TryWrapMapping"/>).</summary>
    private readonly Dictionary<nint, MappingEntry> _mappings = [];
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
            options.ResolveConcurrentWorkgroups(info.ConcurrentWorkgroups), 0, options.Storage);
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

    /// <summary>The retained <c>MTLCommandQueue</c>; command queues are thread-safe, so segments of different models share it.</summary>
    internal nint Queue { get; }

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

    public long AvailableMemory => GetMemoryInfo().Available;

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

    /// <summary>The submission budget in ms (0 = unlimited).</summary>
    public double SubmissionBudgetMs => Code.SubmissionBudgetMs;

    /// <summary>The working-set recommendation of the GPU as the total, the device's own allocations as the usage.</summary>
    public DeviceMemoryInfo GetMemoryInfo()
    {
        long ours = Interlocked.Read(ref _used);
        long allocated = (long)ObjCRuntime.SendUInt64(Properties.Handle, Selectors.CurrentAllocatedSize);
        return new DeviceMemoryInfo(DeviceMemoryLimits.Apply(Info.TotalMemory, _limits.DeviceMemory), _budget, Math.Max(ours, allocated), ours, false);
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
            int fallbacks = Interlocked.Increment(ref PipelineFallbacks);
            Console.Error.WriteLine($"[mtl] fallback {fallbacks}, segment {segment.Index}: {e.Message.Split('\n')[0]}; compiling it again without {string.Join(", ", s_fallbackFeatures)}");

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

    private ICompiledSegment CompileProgram(GraphSegment segment, CompileOptions options)
    {
        var cache = options.CacheFor?.Invoke(this) ?? _ownArtifacts.For(this);
        EnsureArchive(cache);
        var program = Code.Lower(segment, this, options, cache, out var kernels);
        options.CancellationToken.ThrowIfCancellationRequested();

        Interlocked.Add(ref _kernelsNeeded, kernels.Count);
        Interlocked.Add(ref _kernelsFromCache, kernels.Count(k => k.FromCache));
        // Slang keeps compiling in the background while the weights are copied; pipelines are created as the kernels complete.
        var compiling = new LoadProgressCounter(options.Progress, LoadStage.Compiling, kernels.Count, Info.Name, kernels.Count(k => k.FromCache));
        var deviceStage = new LoadProgressCounter(options.Progress, LoadStage.DeviceCompiling, kernels.Count, Info.Name);
        var pipelines = CreatePipelines(kernels, cache, compiling, deviceStage, options.CancellationToken);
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

        _archiveSaves?.Request();
        if (DiagnosticSwitches.LoadTiming)
        {
            Console.Error.WriteLine($"[load] kernels and pipelines segment {segment.Index}: waited {waitTimer.ElapsedMilliseconds} ms for {kernels.Count} kernels; slang {SlangCompiler.Statistics}; {PipelinesCreated} pipelines ({PipelinesFromArchive} from binary archives, {PipelinesFromStoredArchive} of them from the artifact store's, {LibrariesFromMetallibs} libraries from metallibs, {RejectedMetallibs} metallibs refused), {(double)PipelineTicks / Stopwatch.Frequency * 1000:F0} ms summed; segment built in {Stopwatch.GetElapsedTime(0, segmentTicks).TotalMilliseconds:F0} ms, stored archive opened in {Stopwatch.GetElapsedTime(0, _storedArchiveOpenTicks).TotalMilliseconds:F0} ms");
        }

        return compiled;
    }

    /// <summary>Creates the pipelines of <paramref name="kernels"/> in parallel on dedicated threads, waiting for kernels that are still compiling.</summary>
    /// <exception cref="KernelCompilationException">Slang rejected one of the kernels.</exception>
    // Threads of their own, not the thread pool: the bodies block until Slang / NVRTC deliver the kernel, which made the pool of a
    // hosting process grow to 150+ threads and starved its awaited work for seconds (#386).
    private Task CreatePipelines(IReadOnlyList<CompiledKernel> kernels, ICompilationCache? cache, LoadProgressCounter compiling, LoadProgressCounter device, CancellationToken ct)
        => LoadThreads.ForEachAsync(kernels, Environment.ProcessorCount, kernel =>
        {
            kernel.Wait(ct);
            compiling.Add();
            Pipeline(kernel, cache);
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
    internal MetalPipeline Pipeline(CompiledKernel kernel, ICompilationCache? cache = null)
        => _pipelines.GetOrAdd(kernel.CacheKey, _ => new Lazy<MetalPipeline>(() => CreatePipeline(kernel, cache))).Value;

    private MetalPipeline CreatePipeline(CompiledKernel kernel, ICompilationCache? cache)
    {
        long start = Stopwatch.GetTimestamp();
        var source = MetalKernelSource.Parse(kernel);
        if (DiagnosticSwitches.DumpSourceDirectory is { } dump)
        {
            Directory.CreateDirectory(dump);
            File.WriteAllText(Path.Combine(dump, $"{Path.GetFileNameWithoutExtension(kernel.Name)}_{kernel.EntryPoint}_{kernel.CacheKey[..12]}.metal"), source.Source);
        }

        ReadOnlyMemory<byte>? metallib = null;
        if (InvalidSourceFor?.Invoke(kernel) == true)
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
                return CreatePipelineOnce(kernel, source, metallib, start);
            }
            catch (KernelCompilationException e)
            {
                failure = e;
            }
        }

        throw failure!;
    }

    /// <summary>Attempts at creating one pipeline, and the pause before the second.</summary>
    private const int PipelineAttempts = 2;
    private const int PipelineRetryDelayMs = 250;

    private MetalPipeline CreatePipelineOnce(CompiledKernel kernel, MetalKernelSource source, ReadOnlyMemory<byte>? metallib, long start)
    {
        var (library, function) = Function(source, metallib, $"{kernel.Name}:{kernel.EntryPoint} ({kernel.CacheKey})");
        try
        {
            nint state = _archive is { } archive ? FromArchive(archive, function) : 0;
            bool fromStore = false;
            if (state == 0 && _storedArchive is { } stored)
            {
                state = FromArchive(stored, function);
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
            else if (_recorder is { } recorder)
            {
                // Compiled here: kept for the artifact store's archive, which the next process (or a new build of the host) loads.
                recorder.Record(Foundation.Retain(library), Foundation.Retain(function));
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

    /// <summary>Compiles the MSL of a kernel (fast math off) and returns the retained library and kernel function.</summary>
    /// <exception cref="KernelCompilationException">Metal rejected the source.</exception>
    private (nint Library, nint Function) CompileFunction(MetalKernelSource source, string what)
    {
        using var pool = AutoreleasePool.Push();
        nint options = Foundation.New("MTLCompileOptions");
        try
        {
            ObjCRuntime.SendVoidBool(options, Selectors.SetFastMathEnabled, DiagnosticSwitches.FastMath ? (byte)1 : (byte)0);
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
    /// This device's binary archive in the artifact store (#655): the same target and key as the device stage a package stores
    /// (<see cref="ArchiveTargetOf"/>: GPU architecture, OS build, kernel ABI), so models loaded from GGUF files or built in code, which
    /// have no package, get their GPU code from there after the first load. Opens it for pipeline lookups and starts the recorder that
    /// merges the pipelines this device compiles into it (<see cref="PipelineArchiveRecorder"/>, saved by <see cref="ArchiveSaveSchedule"/>).
    /// Off without an artifact store or with <c>SHARPLIGHT_MTL_ARCHIVE_STORE=0</c>.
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
            if (store.TryGet(BinaryArchiveKey, out var data) && !data.IsEmpty)
            {
                _storedArchive = MetalBinaryArchive.Load(Properties.Handle, data.Span, Options.Storage);
                if (_storedArchive is null)
                {
                    Interlocked.Increment(ref RejectedDeviceCode);
                    store.Remove(BinaryArchiveKey);
                }
            }

            var recorder = new PipelineArchiveRecorder(store, BinaryArchiveKey,
                bytes => MetalBinaryArchive.Load(Properties.Handle, bytes.Span, Options.Storage),
                () => MetalBinaryArchive.CreateEmpty(Properties.Handle, Options.Storage),
                () => store.Remove(BinaryArchiveKey), Foundation.Release, MaxStoredArchiveBytes);
            _archiveSaves = new ArchiveSaveSchedule(() => recorder.HasPending, recorder.Save);
            _recorder = recorder;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // The store is only an accelerator: an unwritable cache folder leaves pipelines to Metal's own cache.
        }
    }

    /// <summary>
    /// Stores the device stage of <paramref name="portable"/> in this device's archive in the artifact store (#663, prepare without
    /// serving): creates each kernel's pipeline, records it like a pipeline compiled at load (<see cref="PipelineArchiveRecorder"/>, merged
    /// into the stored archive with the pipelines of other models) and saves at once. Without the stored archive (no artifact store,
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
            ReadOnlyMemory<byte>? metallib = MetalLibraries.Find(portable, key);
            using var pool = AutoreleasePool.Push();
            var (library, function) = Function(MetalKernelSource.Parse(kernel), metallib, key);
            nint error = 0;
            Foundation.Release(ObjCRuntime.Send(Properties.Handle, Selectors.NewComputePipelineStateWithFunction, function, &error));
            if (_recorder is { } recorder)
            {
                recorder.Record(library, function);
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

            using var archive = MetalBinaryArchive.CreateEmpty(Properties.Handle, Options.Storage);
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
        Residency?.Add(handle);
        return new MetalBuffer(handle, size);
    }

    /// <summary>
    /// A view of <paramref name="bytes"/> at <paramref name="pointer"/> inside the file mapping [<paramref name="mappingBase"/>,
    /// + <paramref name="mappingLength"/>): the whole mapping is wrapped once per device (one <c>newBufferWithBytesNoCopy</c>, its
    /// pages touched in parallel first so that wrapping does not fault them in one by one) and shared by every weight in it,
    /// reference counted. Returns null when Metal refuses the memory (the caller copies instead).
    /// </summary>
    internal MetalBuffer? TryWrapMapping(nint pointer, long bytes, nint mappingBase, long mappingLength)
    {
        lock (_mappings)
        {
            if (!_mappings.TryGetValue(mappingBase, out var entry))
            {
                long page = Environment.SystemPageSize;
                long start = mappingBase & ~(page - 1);
                long end = (mappingBase + mappingLength + page - 1) & ~(page - 1);
                Prefault((byte*)mappingBase, mappingLength, page);
                nint handle = ObjCRuntime.Send(Properties.Handle, Selectors.NewBufferWithBytesNoCopy, (void*)start, (nuint)(end - start), MetalConstants.SharedUntracked, 0);
                if (handle == 0)
                {
                    return null;
                }

                Residency?.Add(handle);
                entry = new MappingEntry(handle, (nint)start);
                _mappings[mappingBase] = entry;
            }

            entry.References++;
            return new MetalBuffer(entry.Handle, bytes, pointer - entry.Start, wrapsHostMemory: true, mapping: mappingBase);
        }
    }

    /// <summary>Reads one byte per page of [<paramref name="data"/>, + <paramref name="length"/>) on several threads.</summary>
    private static void Prefault(byte* data, long length, long page)
    {
        const long PagesPerTask = 1024;
        nint start = (nint)data;
        long pages = (length + page - 1) / page;
        Parallel.For(0, (pages + PagesPerTask - 1) / PagesPerTask, LoadThreads.Options, task =>
        {
            long sum = 0;
            long last = Math.Min(pages, (task + 1) * PagesPerTask);
            for (long p = task * PagesPerTask; p < last; p++)
            {
                sum += ((byte*)start)[p * page];
            }

            GC.KeepAlive(sum);
        });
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
                var entry = _mappings[buffer.Mapping];
                if (--entry.References == 0)
                {
                    Residency?.Remove(entry.Handle);
                    Foundation.Release(entry.Handle);
                    _mappings.Remove(buffer.Mapping);
                }
            }

            return;
        }

        if (!buffer.WrapsHostMemory)
        {
            Interlocked.Add(ref _used, -buffer.Bytes);
        }

        Residency?.Remove(buffer.Handle);
        buffer.Release();
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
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
        _storedArchive?.Dispose();
        _archive?.Dispose();
        Residency?.Dispose();
        Foundation.Release(Queue);
    }
}
