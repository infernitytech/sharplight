using System.Diagnostics;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;

namespace Sharplight.Vulkan;

/// <summary>
/// A compile-only Vulkan device for a <see cref="DeviceProfile"/>, the device of the portable stage
/// (<see cref="VulkanProvider.CompilePortableAsync"/>): lowers segments and compiles their kernels to SPIR-V exactly like a
/// <see cref="VulkanDevice"/> with that profile, without a Vulkan driver. Only the code tier is produced; the compiled segments
/// cannot run. Memory figures come from <see cref="DeviceProfile.TotalMemory"/> (plenty when unknown) so placement works as usual.
/// </summary>
internal sealed class VulkanProfileDevice : IComputeDevice
{
    /// <summary>Memory assumed when the profile does not state it, so placement never runs out.</summary>
    private const long UnknownMemoryBytes = 1L << 40;

    private readonly SpirvCodeGenerator _code;
    /// <summary>Records compilations that come without a model-level cache (graphs built in code) into the artifact store.</summary>
    private readonly CompilationArtifacts _ownArtifacts = new();
    private readonly System.Collections.Concurrent.ConcurrentDictionary<string, string> _kernelNames = new(StringComparer.Ordinal);

    public VulkanProfileDevice(DeviceProfile profile, DeviceOptions options)
    {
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
            PrefersGraphFrontEnds = profile.Kind == DeviceKind.DiscreteGpu,
            ConcurrentWorkgroups = profile.ConcurrentWorkgroups,
            Capabilities = profile.Properties,
        };
        EnabledFeatures = DeviceFeatures.Effective(Info.Features, options.DisabledFeatures);
        _code = new SpirvCodeGenerator(profile.SubgroupSize, profile.MaxSharedMemory, EnabledFeatures,
            options.ResolveSubmissionBudgetMs(profile.SubmissionBudgetMs),
            options.ResolveConcurrentWorkgroups(profile.ConcurrentWorkgroups),
            SpirvCodeGenerator.ComputeUnitsOf(profile.Properties), SpirvCodeGenerator.CrossWorkgroupFencesOf(profile.Properties),
            SpirvCodeGenerator.MaxWorkgroupThreadsOf(profile.Properties), options.Storage);
        ArtifactStore = ArtifactStore.For(options);
        ArtifactTargets = [_code.CreateCodeTarget(Info.Provider)];
    }

    /// <summary>
    /// Every kernel the device lowered: code-tier entry key (<c>kernel/&lt;hash&gt;</c>) to <c>file:entry</c>, for diagnostics and tests
    /// that inspect the generated code (#710).
    /// </summary>
    internal IReadOnlyDictionary<string, string> KernelNames => _kernelNames;

    /// <summary>The persistent artifact store this device's compilations consult and record into.</summary>
    public ArtifactStore? ArtifactStore { get; }

    /// <summary>The profile the device was opened for.</summary>
    public DeviceProfile Profile { get; }

    public DeviceInfo Info { get; }

    /// <summary>
    /// Always true: segments run as device submissions, so counts are read back with the outputs, also on CPU implementations such
    /// as Mesa's llvmpipe, which report <see cref="DeviceKind.Cpu"/> (#373).
    /// </summary>
    public bool PublishesCountsAtSegmentEnd => true;

    public IReadOnlySet<string> EnabledFeatures { get; }

    /// <summary>Only the code tier: binaries need the driver.</summary>
    public IReadOnlyList<ArtifactTarget> ArtifactTargets { get; }

    public long AvailableMemory => Info.TotalMemory;

    /// <summary>
    /// As on the profiled device: without sparse binding a weight buffer is one allocation of at most <c>max_memory_allocation</c> bytes
    /// (#747), so precompiling splits the same weights the device's own loads split.
    /// </summary>
    public long LargestWeightBuffer
        => Profile.Properties.GetValueOrDefault("sparse_binding") is "False"
           && long.TryParse(Profile.Properties.GetValueOrDefault("max_memory_allocation"), System.Globalization.CultureInfo.InvariantCulture, out long max) && max > 0
            ? max : long.MaxValue;

    public OpSupport Supports(Node node) => GraphLowerer.Supports(node);

    /// <summary>Lowers the segment and waits for all its kernels; a kernel Slang rejects fails the compilation.</summary>
    /// <exception cref="KernelCompilationException">Slang rejected one of the kernels.</exception>
    public ICompiledSegment Compile(GraphSegment segment, CompileOptions options)
    {
        var cache = options.CacheFor?.Invoke(this) ?? _ownArtifacts.For(this);
        var program = _code.Lower(segment, this, options, cache, out var kernels);
        ActivationArenaLimit.Check(program, segment.Index, options, LargestWeightBuffer, Info.Name);
        foreach (var kernel in kernels)
        {
            _kernelNames.TryAdd(SlangCompiler.KernelKeyPrefix + kernel.CacheKey, $"{kernel.Name}:{kernel.EntryPoint}");
        }

        var stopwatch = Stopwatch.StartNew();
        KernelWait.All(kernels, options, Info.Name);

        if (DiagnosticSwitches.LoadTiming)
        {
            Console.Error.WriteLine($"[load] kernels segment {segment.Index}: waited {stopwatch.ElapsedMilliseconds} ms for {kernels.Count} kernels; slang {SlangCompiler.Statistics}");
        }

        return new CompileOnlySegment(segment, program);
    }

    public DeviceProfile CreateProfile() => Profile;

    /// <summary>Nothing to release: the device holds no driver objects.</summary>
    public void Dispose()
    {
    }
}
