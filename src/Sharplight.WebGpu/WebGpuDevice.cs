using System.Globalization;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;

namespace Sharplight.WebGpu;

/// <summary>
/// An opened WebGPU device: compiles segments to WGSL (<see cref="WebGpuCodeGenerator"/>) and runs them (<see cref="WebGpuSegment"/>).
/// One device holds one WebGPU device and queue; its calls are not thread-safe, so segments serialize on <see cref="Gate"/>.
/// </summary>
internal sealed class WebGpuDevice : IComputeDevice
{
    // SHARPLIGHT_WEBGPU_PLAIN_ACCESS=0 keeps the relaxed atomic word accesses of kernels that need no atomics (#2132; an A/B switch).
    private static readonly bool s_plainAccess = FeatureToggles.ReadBool("SHARPLIGHT_WEBGPU_PLAIN_ACCESS") ?? true;

    // SHARPLIGHT_WEBGPU_DROP_UNUSED_SLOTS=0 keeps all buffer slots in every pipeline, the unused ones bound to dummy buffers (#2188; A/B).
    private static readonly bool s_dropUnusedSlots = FeatureToggles.ReadBool("SHARPLIGHT_WEBGPU_DROP_UNUSED_SLOTS") ?? true;

    // SHARPLIGHT_WEBGPU_SWITCH_CHAINS=0 keeps the WGSL switches (the slot dispatch) instead of if / else chains (#2147; A/B).
    private static readonly bool s_switchChains = FeatureToggles.ReadBool("SHARPLIGHT_WEBGPU_SWITCH_CHAINS") ?? true;

    // SHARPLIGHT_WEBGPU_DUMP_PIPELINES=<dir> writes the WGSL of every pipeline as it is handed to the WebGPU implementation, after the
    // per-launch passes, and compiles <name>.subst instead where one exists (#2483; a diagnostic, beside SHARPLIGHT_DUMP_KERNELS' output).
    private static readonly string? s_dumpPipelines = FeatureToggles.Read("SHARPLIGHT_WEBGPU_DUMP_PIPELINES") is { Length: > 0 } d ? d : null;

    private readonly Dictionary<(string Kernel, uint ReadOnlySlots, string Shape), WebGpuPipeline> _pipelines = [];
    private readonly Dictionary<int, WebGpuPipeline> _transitionPipelines = [];
    private readonly CompilationArtifacts _ownArtifacts = new();
    private readonly Dictionary<nint, ulong> _bankAddresses = [];
    private readonly Lock _copyLock = new();
    private Task _copies = Task.CompletedTask;
    private bool _disposed;

    /// <param name="context">The opened context (owned by the device from here on).</param>
    /// <param name="summary">What the provider measured about the adapter.</param>
    /// <param name="info">The device info.</param>
    /// <param name="options">Device options.</param>
    /// <param name="disableUniformityAnalysis"><see cref="WebGpuProviderOptions.DisableUniformityAnalysis"/>.</param>
    public WebGpuDevice(WebGpuContext context, WebGpuAdapterSummary summary, DeviceInfo info, DeviceOptions options, bool disableUniformityAnalysis = false)
    {
        DisableUniformityAnalysis = disableUniformityAnalysis;
        Options = options;
        Context = context;
        Summary = summary;
        Info = info;
        EnabledFeatures = DeviceFeatures.Effective(info.Features, options.DisabledFeatures);
        Code = new WebGpuCodeGenerator(summary.KernelSubgroupSize, summary.LogicalSubgroups, summary.BufferSlots, summary.Limits.MaxComputeWorkgroupStorageSize,
            (int)summary.Limits.MaxComputeInvocationsPerWorkgroup, EnabledFeatures, options.ResolveSubmissionBudgetMs(info.SubmissionBudgetMs),
            options.ResolveConcurrentWorkgroups(info.ConcurrentWorkgroups), options.Storage);
        ArtifactStore = ArtifactStore.For(options);
        ArtifactTargets = [Code.CreateCodeTarget(info.Provider)];
    }

    /// <summary>The options the device was opened with.</summary>
    public DeviceOptions Options { get; }

    /// <summary>Whether kernels are compiled with Chromium's uniformity analysis turned off.</summary>
    public bool DisableUniformityAnalysis { get; }

    /// <summary>The WebGPU objects.</summary>
    public WebGpuContext Context { get; }

    /// <summary>Serializes the device's WebGPU calls (segments of several models may run on it from different threads).</summary>
    public Lock Gate { get; } = new();

    /// <summary>The adapter's limits and features.</summary>
    public WebGpuAdapterSummary Summary { get; }

    /// <summary>Lowering and WGSL generation for this device.</summary>
    public WebGpuCodeGenerator Code { get; }

    /// <summary>States shared by the segments of one graph on this device (keyed by <see cref="CompileOptions.StateScope"/>).</summary>
    public ConditionalWeakTable<object, Dictionary<StateDefinition, WebGpuBuffer>> SharedStates { get; } = new();

    /// <summary>
    /// Buffers shared by the segments of one graph on this device (keyed by <see cref="CompileOptions.StateScope"/>, then by purpose): the
    /// streamed-weight memories (#2186; one buffer per weight rank and <see cref="CompileOptions.StreamBuffer"/>), the sparse expert banks,
    /// the activation buffers by name and the memory of the values crossing segments (#2291).
    /// </summary>
    public ConditionalWeakTable<object, Dictionary<string, SharedArena<WebGpuBuffer>>> SharedArenas { get; } = new();

    /// <inheritdoc />
    public DeviceInfo Info { get; }

    /// <inheritdoc />
    /// <remarks>Streamed weights are written into shared buffers with queue writes before each execution (#2186).</remarks>
    public bool StreamsWeights => true;

    /// <inheritdoc />
    /// <remarks>
    /// The selected experts are written from the mapped banks into the sparse banks with queue writes; the execution, copies included, runs on a
    /// worker thread (#2186).
    /// </remarks>
    public bool StreamsSelectedExperts => true;

    /// <inheritdoc />
    /// <remarks>Queue writes copy the expert cache's slots before they return, so the slots are released right after (#2186).</remarks>
    public bool StreamsFromExpertCache => true;

    /// <inheritdoc />
    public IReadOnlySet<string> EnabledFeatures { get; }

    /// <inheritdoc />
    public ArtifactStore? ArtifactStore { get; }

    /// <inheritdoc />
    public IReadOnlyList<ArtifactTarget> ArtifactTargets { get; }

    /// <inheritdoc />
    public long AvailableMemory => Info.TotalMemory;

    /// <inheritdoc />
    /// <remarks>One (#2291): the host writes the inputs another device's segment produced with queue writes into the same memory.</remarks>
    public int SharedSegmentIoCopies => 1;

    /// <inheritdoc />
    /// <remarks>
    /// A launch binds each buffer as one storage binding (at most <c>maxStorageBufferBindingSize</c>) and addresses at most 2^offset bits
    /// bytes of it (28 above 8 slots, 29 else; Kernels/wgsl_ptr.slang), so larger weights are split into row ranges (#2132: a 327 MB f16
    /// vocabulary projection read garbage past 256 MB). <see cref="DeviceMemoryLimits.MaxAllocation"/> lowers it further.
    /// </remarks>
    public long LargestWeightBuffer => Math.Min(Options.MemoryLimits.MaxAllocation ?? long.MaxValue, (long)Math.Min(Summary.Limits.MaxBufferSize,
        Math.Min(Summary.Limits.MaxStorageBufferBindingSize, 1UL << (Code.BufferSlots > 8 ? 28 : 29))));

    /// <summary>
    /// Runs <paramref name="copy"/> (writes into streamed-weight memories or sparse banks, #2186) on a worker thread after every copy queued
    /// before it has finished: the copies of the device's segments are queue writes in the order the segments asked for them, so a copy
    /// into a memory never interleaves with an earlier one into the same memory (a model's load-time copy of its last streamed segment
    /// and the first pass's copy of its first one).
    /// </summary>
    /// <param name="copy">The copy; it takes <see cref="Gate"/> for its device calls.</param>
    /// <returns>The copy's task (faulted when it fails; a failure does not stop the copies after it).</returns>
    public Task QueueCopy(Action copy)
    {
        lock (_copyLock)
        {
            return _copies = _copies.ContinueWith(_ => copy(), CancellationToken.None, TaskContinuationOptions.DenyChildAttach, TaskScheduler.Default);
        }
    }

    /// <summary>Waits until the copies <see cref="QueueCopy"/> queued so far have finished (their failures surface through their own tasks).</summary>
    public void WaitForCopies()
    {
        Task copies;
        lock (_copyLock)
        {
            copies = _copies;
        }

        ((IAsyncResult)copies).AsyncWaitHandle.WaitOne();
    }

    /// <summary>
    /// A device-wide address for a buffer, for <see cref="Runtime.Experts.IDiskExpertBankSegment.DiskBankRanges"/> (WebGPU buffers have none): buffers get
    /// 2^40-byte ranges of their own, in the order they are first asked for.
    /// </summary>
    /// <param name="buffer">The buffer handle.</param>
    public ulong AddressOf(nint buffer)
    {
        lock (_bankAddresses)
        {
            if (!_bankAddresses.TryGetValue(buffer, out ulong address))
            {
                _bankAddresses[buffer] = address = (ulong)(_bankAddresses.Count + 1) << 40;
            }

            return address;
        }
    }

    /// <inheritdoc />
    public OpSupport Supports(Node node) => GraphLowerer.Supports(node);

    /// <inheritdoc />
    public ICompiledSegment Compile(GraphSegment segment, CompileOptions options)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var cache = options.CacheFor?.Invoke(this) ?? _ownArtifacts.For(this);
        var program = Code.Lower(segment, this, options, cache, out var kernels);
        KernelWait.All(kernels, options, Info.Name);
        return new WebGpuSegment(this, segment, program, options);
    }

    /// <inheritdoc />
    public DeviceProfile CreateProfile() => WebGpuCodeGenerator.CreateProfile(Info, Code.SubgroupSize, Code.LogicalSubgroups, Code.BufferSlots, Code.MaxSharedMemory, EnabledFeatures,
        Code.SubmissionBudgetMs, Code.ConcurrentWorkgroups, Info.Capabilities);

    /// <summary>
    /// The pipeline of a kernel for one launch shape, created on first use (the WebGPU implementation compiles the WGSL then): the slots of
    /// <paramref name="readOnlySlots"/> bound read-only where the kernel's WGSL allows it (<see cref="WebGpuPipeline.ReadOnlySlots"/> says
    /// which) and the pointer arguments' slots compiled in (<see cref="WgslSlotSpecialization"/>).
    /// </summary>
    /// <param name="kernel">The kernel.</param>
    /// <param name="readOnlySlots">The slots the launch only reads (bit k = slot k); 0 for none.</param>
    /// <param name="pointerSlots">The slot of each pointer argument, or empty to read them from the parameters.</param>
    /// <param name="foldedGrid">True for the variant that runs grids above the device's workgroups per dimension (<see cref="WgslGridFold"/>).</param>
    /// <param name="bufferCount">The number of buffers the launch binds (slots 0 to <paramref name="bufferCount"/> - 1; the others are
    /// removed, <see cref="WgslSlotSpecialization.DropUnusedSlots"/>), or -1 to keep every slot.</param>
    /// <param name="transitionBindings">
    /// Read-only storage bindings the layout gets after the launch's own slots, which the kernel never reads (#2641): a launch that starts a
    /// barrier batch binds the buffers of the batch's transition there instead of a transition dispatch of its own. The pipeline has them
    /// only where the unused slots were removed and the device's storage buffer slots hold them (<see cref="WebGpuPipeline.TransitionBindings"/>
    /// says how many it has; 0 otherwise).
    /// </param>
    /// <exception cref="WebGpuException">The WGSL does not compile on this device.</exception>
    /// <exception cref="NotSupportedException"><paramref name="foldedGrid"/> and the kernel's entry point cannot be folded.</exception>
    public WebGpuPipeline Pipeline(CompiledKernel kernel, uint readOnlySlots = 0, int[]? pointerSlots = null, bool foldedGrid = false, int bufferCount = -1,
        int transitionBindings = 0)
    {
        pointerSlots ??= [];
        bufferCount = s_dropUnusedSlots && bufferCount >= 0 ? Math.Min(bufferCount, Code.BufferSlots) : Code.BufferSlots;
        string slots = string.Join(',', pointerSlots) + (foldedGrid ? "|fold" : "") + string.Create(CultureInfo.InvariantCulture, $"|{bufferCount}")
            + (transitionBindings > 0 ? string.Create(CultureInfo.InvariantCulture, $"|+{transitionBindings}") : "");
        lock (Gate)
        {
            if (_pipelines.TryGetValue((kernel.CacheKey, readOnlySlots, slots), out var known))
            {
                return known;
            }

            string wgsl = Encoding.UTF8.GetString(kernel.Code);
            var source = WebGpuKernelSource.Parse(wgsl, Context.StandardSubgroups, DisableUniformityAnalysis);
            string code = WgslSlotSpecialization.DropUnusedSlots(source.Wgsl, bufferCount, out bool dropped);
            int storageBindings = dropped ? bufferCount : Code.BufferSlots;
            if (!dropped || storageBindings + transitionBindings > Code.BufferSlots)
            {
                // The kernel declares every slot, or the extra bindings would exceed the device's storage buffers per stage.
                transitionBindings = 0;
            }

            code = WgslSlotSpecialization.Apply(code, readOnlySlots, out uint applied);
            if (applied != readOnlySlots && _pipelines.TryGetValue((kernel.CacheKey, applied, slots), out known))
            {
                return _pipelines[(kernel.CacheKey, readOnlySlots, slots)] = known;
            }

            if (s_plainAccess)
            {
                code = WgslSlotSpecialization.PlainAccess(code, out _);
            }

            code = WgslSlotSpecialization.ConstantSlots(code, pointerSlots);
            if (foldedGrid && !WgslGridFold.TryApply(code, out code))
            {
                throw new NotSupportedException($"{kernel.Name}:{kernel.EntryPoint}: the entry point cannot run a grid above WebGPU's workgroups per dimension.");
            }

            if (s_switchChains)
            {
                code = WgslSwitchLowering.Apply(code, out _);
            }

            uint immediateBytes = 0;
            if (Context.ImmediateBytes > 0 && WgslImmediates.TryApply(code, Context.ImmediateBytes, out string withImmediates, out uint bytes))
            {
                code = withImmediates;
                immediateBytes = bytes;
            }

            if (s_dumpPipelines is { } dumpDir)
            {
                code = DumpPipeline(dumpDir, kernel, applied, slots, code);
            }

            try
            {
                uint layoutReadOnly = applied | (transitionBindings > 0 ? ((1u << transitionBindings) - 1) << storageBindings : 0);
                var (pipeline, layout) = Context.CreateComputePipeline(code, source.EntryPoint, storageBindings + transitionBindings, layoutReadOnly, immediateBytes);
                var created = new WebGpuPipeline(pipeline, layout, storageBindings, applied, immediateBytes, transitionBindings);
                _pipelines[(kernel.CacheKey, applied, slots)] = created;
                return _pipelines[(kernel.CacheKey, readOnlySlots, slots)] = created;
            }
            catch (WebGpuException e)
            {
                throw new WebGpuException($"{kernel.Name}:{kernel.EntryPoint}: {e.Message}");
            }
        }
    }

    // SHARPLIGHT_WEBGPU_DUMP_PIPELINES: writes the pipeline's final WGSL to <dir>/<kernel>-<entry>-<hash of the launch shape>.wgsl (the
    // name is the same in every process) and returns the text of <name>.subst beside it instead, if present, to time hand-edited WGSL.
    private static string DumpPipeline(string dumpDir, CompiledKernel kernel, uint readOnlySlots, string shape, string code)
    {
        Directory.CreateDirectory(dumpDir);
        string hash = Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(
            string.Create(CultureInfo.InvariantCulture, $"{kernel.CacheKey}|{readOnlySlots}|{shape}"))), 0, 4);
        string name = $"{kernel.Name}-{kernel.EntryPoint}-{hash}.wgsl";
        File.WriteAllText(Path.Combine(dumpDir, name), code);
        string substitute = Path.Combine(dumpDir, name + ".subst");
        if (!File.Exists(substitute))
        {
            return code;
        }

        Console.Error.WriteLine($"[webgpu] {name}: compiling {name}.subst instead");
        return File.ReadAllText(substitute);
    }

    /// <summary>
    /// A pipeline that binds <paramref name="buffers"/> read-only storage buffers (bindings 0 to <paramref name="buffers"/> - 1) and runs
    /// nothing (#2460): dispatched with no workgroups before a barrier batch, it moves the buffers that the batch's later launches only
    /// read into wgpu's read-only state, so the barrier of that move comes before the batch and not between its launches.
    /// </summary>
    /// <param name="buffers">The number of buffers, 1 to the device's storage buffers per stage.</param>
    public WebGpuPipeline TransitionPipeline(int buffers)
    {
        lock (Gate)
        {
            if (!_transitionPipelines.TryGetValue(buffers, out var known))
            {
                // Binding 0 is the parameter binding of a layout without immediates (read-only); bindings 1 .. n - 1 follow.
                var (pipeline, layout) = Context.CreateComputePipeline("@compute @workgroup_size(1) fn main() {}\n", "main", buffers - 1,
                    buffers > 1 ? (1u << (buffers - 1)) - 1 : 0);
                _transitionPipelines[buffers] = known = new WebGpuPipeline(pipeline, layout, buffers - 1);
            }

            return known;
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        lock (Gate)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            foreach (var p in _pipelines.Values.Distinct().Concat(_transitionPipelines.Values))
            {
                Context.ReleasePipeline(p.Pipeline);
                Context.ReleaseBindGroupLayout(p.Layout);
            }

            _pipelines.Clear();
            Context.Dispose();
        }
    }
}
