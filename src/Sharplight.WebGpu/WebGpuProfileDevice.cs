using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;

namespace Sharplight.WebGpu;

/// <summary>
/// A compile-only device of a WebGPU profile: lowers every segment and compiles its kernels to WGSL exactly as an opened device would,
/// without a GPU or a WebGPU implementation. Its segments cannot run.
/// </summary>
internal sealed class WebGpuProfileDevice : IComputeDevice
{
    private const long UnknownMemoryBytes = 1L << 40;

    private readonly WebGpuCodeGenerator _code;
    private readonly CompilationArtifacts _ownArtifacts = new();

    /// <param name="profile">A profile of code target <c>wgsl_sg&lt;N&gt;[v]_s&lt;slots&gt;</c>.</param>
    /// <param name="options">Device options.</param>
    /// <exception cref="ArgumentException">The profile is not a WebGPU one.</exception>
    public WebGpuProfileDevice(DeviceProfile profile, DeviceOptions options)
    {
        if (!WebGpuCodeGenerator.TryParseCodeTarget(profile.CodeTarget, out int subgroupSize, out bool logical, out int slots))
        {
            throw new ArgumentException($"Code target '{profile.CodeTarget}' is not a WebGPU target (wgsl_sg<N>[v]_s<slots>).", nameof(profile));
        }

        Profile = profile;
        Info = new DeviceInfo
        {
            Provider = profile.Provider,
            Index = -1,
            Name = profile.Name,
            Kind = profile.Kind,
            TotalMemory = profile.TotalMemory > 0 ? profile.TotalMemory : UnknownMemoryBytes,
            Vendor = profile.Vendor,
            Features = new HashSet<string>(profile.Features, StringComparer.OrdinalIgnoreCase),
            SubmissionBudgetMs = profile.SubmissionBudgetMs,
            ConcurrentWorkgroups = profile.ConcurrentWorkgroups,
            Capabilities = profile.Properties,
        };
        EnabledFeatures = DeviceFeatures.Effective(Info.Features, options.DisabledFeatures);
        _code = new WebGpuCodeGenerator(subgroupSize, logical, slots, profile.MaxSharedMemory, WebGpuCodeGenerator.WorkgroupThreadsOf(profile.Properties), EnabledFeatures,
            options.ResolveSubmissionBudgetMs(profile.SubmissionBudgetMs), options.ResolveConcurrentWorkgroups(profile.ConcurrentWorkgroups), options.Storage);
        ArtifactStore = ArtifactStore.For(options);
        ArtifactTargets = [_code.CreateCodeTarget(Info.Provider)];
    }

    /// <inheritdoc />
    public ArtifactStore? ArtifactStore { get; }

    /// <summary>The profile.</summary>
    public DeviceProfile Profile { get; }

    /// <inheritdoc />
    public DeviceInfo Info { get; }

    /// <inheritdoc />
    public IReadOnlySet<string> EnabledFeatures { get; }

    /// <inheritdoc />
    public IReadOnlyList<ArtifactTarget> ArtifactTargets { get; }

    /// <inheritdoc />
    public long AvailableMemory => Info.TotalMemory;

    /// <inheritdoc />
    public OpSupport Supports(Node node) => GraphLowerer.Supports(node);

    /// <inheritdoc />
    public ICompiledSegment Compile(GraphSegment segment, CompileOptions options)
    {
        var cache = options.CacheFor?.Invoke(this) ?? _ownArtifacts.For(this);
        var program = _code.Lower(segment, this, options, cache, out var kernels);
        KernelWait.All(kernels, options, Info.Name);
        return new CompileOnlySegment(segment, program);
    }

    /// <inheritdoc />
    public DeviceProfile CreateProfile() => Profile;

    /// <inheritdoc />
    public void Dispose()
    {
    }
}
