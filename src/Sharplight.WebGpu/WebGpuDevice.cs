using System.Globalization;
using System.Runtime.CompilerServices;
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

    private readonly Dictionary<(string Kernel, uint ReadOnlySlots, string Shape), WebGpuPipeline> _pipelines = [];
    private readonly CompilationArtifacts _ownArtifacts = new();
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

    /// <inheritdoc />
    public DeviceInfo Info { get; }

    /// <inheritdoc />
    public IReadOnlySet<string> EnabledFeatures { get; }

    /// <inheritdoc />
    public ArtifactStore? ArtifactStore { get; }

    /// <inheritdoc />
    public IReadOnlyList<ArtifactTarget> ArtifactTargets { get; }

    /// <inheritdoc />
    public long AvailableMemory => Info.TotalMemory;

    /// <inheritdoc />
    /// <remarks>
    /// A launch binds each buffer as one storage binding (at most <c>maxStorageBufferBindingSize</c>) and addresses at most 2^offset bits
    /// bytes of it (28 above 8 slots, 29 else; Kernels/wgsl_ptr.slang), so larger weights are split into row ranges (#2132: a 327 MB f16
    /// vocabulary projection read garbage past 256 MB).
    /// </remarks>
    public long LargestWeightBuffer => (long)Math.Min(Summary.Limits.MaxBufferSize,
        Math.Min(Summary.Limits.MaxStorageBufferBindingSize, 1UL << (Code.BufferSlots > 8 ? 28 : 29)));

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
    /// <exception cref="WebGpuException">The WGSL does not compile on this device.</exception>
    /// <exception cref="NotSupportedException"><paramref name="foldedGrid"/> and the kernel's entry point cannot be folded.</exception>
    public WebGpuPipeline Pipeline(CompiledKernel kernel, uint readOnlySlots = 0, int[]? pointerSlots = null, bool foldedGrid = false, int bufferCount = -1)
    {
        pointerSlots ??= [];
        bufferCount = s_dropUnusedSlots && bufferCount >= 0 ? Math.Min(bufferCount, Code.BufferSlots) : Code.BufferSlots;
        string slots = string.Join(',', pointerSlots) + (foldedGrid ? "|fold" : "") + string.Create(CultureInfo.InvariantCulture, $"|{bufferCount}");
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

            try
            {
                var (pipeline, layout) = Context.CreateComputePipeline(code, source.EntryPoint, storageBindings, applied);
                var created = new WebGpuPipeline(pipeline, layout, storageBindings, applied);
                _pipelines[(kernel.CacheKey, applied, slots)] = created;
                return _pipelines[(kernel.CacheKey, readOnlySlots, slots)] = created;
            }
            catch (WebGpuException e)
            {
                throw new WebGpuException($"{kernel.Name}:{kernel.EntryPoint}: {e.Message}");
            }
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
            foreach (var p in _pipelines.Values.Distinct())
            {
                Context.ReleasePipeline(p.Pipeline);
                Context.ReleaseBindGroupLayout(p.Layout);
            }

            _pipelines.Clear();
            Context.Dispose();
        }
    }
}
