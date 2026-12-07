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
    private readonly Dictionary<string, WebGpuPipeline> _pipelines = new(StringComparer.Ordinal);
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
    public long LargestWeightBuffer => (long)Math.Min(Summary.Limits.MaxBufferSize, long.MaxValue);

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

    /// <summary>The pipeline of a kernel, created on first use (the WebGPU implementation compiles the WGSL then).</summary>
    /// <exception cref="WebGpuException">The WGSL does not compile on this device.</exception>
    public WebGpuPipeline Pipeline(CompiledKernel kernel)
    {
        lock (Gate)
        {
            if (_pipelines.TryGetValue(kernel.CacheKey, out var known))
            {
                return known;
            }

            string wgsl = Encoding.UTF8.GetString(kernel.Code);
            var source = WebGpuKernelSource.Parse(wgsl, Context.StandardSubgroups, DisableUniformityAnalysis);
            try
            {
                var (pipeline, layout) = Context.CreateComputePipeline(source.Wgsl, source.EntryPoint, Code.BufferSlots);
                return _pipelines[kernel.CacheKey] = new WebGpuPipeline(pipeline, layout);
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
            foreach (var p in _pipelines.Values)
            {
                Context.ReleasePipeline(p.Pipeline);
                Context.ReleaseBindGroupLayout(p.Layout);
            }

            _pipelines.Clear();
            Context.Dispose();
        }
    }
}
