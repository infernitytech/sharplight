using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;

namespace Sharplight.Hip;

/// <summary>
/// A compile-only device of a HIP profile: lowers every segment and compiles its kernels to code objects for the profile's architecture
/// exactly as an opened device would, without a GPU (hiprtc is needed). Its segments cannot run.
/// </summary>
internal sealed class HipProfileDevice : IComputeDevice
{
    private const long UnknownMemoryBytes = 1L << 40;

    private readonly HipCodeGenerator _code;
    private readonly CompilationArtifacts _ownArtifacts = new();

    /// <param name="profile">A profile of code target <c>hsaco_gfxNNNN</c>.</param>
    /// <param name="options">Device options.</param>
    /// <exception cref="ArgumentException">The profile is not a HIP one.</exception>
    public HipProfileDevice(DeviceProfile profile, DeviceOptions options)
    {
        if (!HipCodeGenerator.TryParseCodeTarget(profile.CodeTarget, out string architecture))
        {
            throw new ArgumentException($"Code target '{profile.CodeTarget}' is not a HIP target (hsaco_gfxNNNN of an RDNA or CDNA GPU).", nameof(profile));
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
        _code = new HipCodeGenerator(architecture, profile.MaxSharedMemory, EnabledFeatures, options.ResolveSubmissionBudgetMs(profile.SubmissionBudgetMs),
            options.ResolveConcurrentWorkgroups(profile.ConcurrentWorkgroups), HipCodeGenerator.ComputeUnitsOf(profile.Properties), options.Storage);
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
