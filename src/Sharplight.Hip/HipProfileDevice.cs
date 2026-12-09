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
    /// <param name="options">Device options: <see cref="DeviceOptions.SubgroupSize"/> overrides the profile's subgroup size (64 on CDNA:
    /// native wave64 kernels, #2077).</param>
    /// <exception cref="ArgumentException">The profile is not a HIP one, or its architecture does not take the subgroup size.</exception>
    public HipProfileDevice(DeviceProfile profile, DeviceOptions options)
    {
        if (!HipCodeGenerator.TryParseCodeTarget(profile.CodeTarget, out string architecture))
        {
            throw new ArgumentException($"Code target '{profile.CodeTarget}' is not a HIP target (hsaco_gfxNNNN of an RDNA or CDNA GPU).", nameof(profile));
        }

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
        int subgroupSize = options.SubgroupSize ?? profile.SubgroupSize;
        if (!HipCodeGenerator.SupportsSubgroupSize(architecture, subgroupSize))
        {
            throw new ArgumentException($"{profile.Name} ({architecture}) lowers for subgroups of 32 lanes{(HipDeviceProperties.IsCdna(architecture) ? " or 64 lanes (its wavefront)" : "")}, not {subgroupSize}.",
                options.SubgroupSize is null ? nameof(profile) : nameof(options));
        }

        // 64-lane subgroups leave the matrix features out (32-lane fragments, HipCodeGenerator.FeaturesFor).
        EnabledFeatures = HipCodeGenerator.FeaturesFor(DeviceFeatures.Effective(Info.Features, options.DisabledFeatures), subgroupSize);
        _code = new HipCodeGenerator(architecture, profile.MaxSharedMemory, EnabledFeatures, options.ResolveSubmissionBudgetMs(profile.SubmissionBudgetMs),
            options.ResolveConcurrentWorkgroups(profile.ConcurrentWorkgroups), HipCodeGenerator.ComputeUnitsOf(profile.Properties), subgroupSize, options.Storage);
        Profile = subgroupSize == profile.SubgroupSize ? profile : new DeviceProfile
        {
            FormatVersion = profile.FormatVersion,
            Provider = profile.Provider,
            Name = profile.Name,
            Vendor = profile.Vendor,
            Kind = profile.Kind,
            TotalMemory = profile.TotalMemory,
            CodeTarget = profile.CodeTarget,
            SubgroupSize = subgroupSize,
            MaxSharedMemory = profile.MaxSharedMemory,
            Features = profile.Features,
            SubmissionBudgetMs = profile.SubmissionBudgetMs,
            ConcurrentWorkgroups = profile.ConcurrentWorkgroups,
            Properties = profile.Properties,
        };
        ArtifactStore = ArtifactStore.For(options);
        ArtifactTargets = [_code.CreateCodeTarget(Info.Provider)];
    }

    /// <inheritdoc />
    public ArtifactStore? ArtifactStore { get; }

    /// <summary>The profile (with the subgroup size the kernels are lowered for).</summary>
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
