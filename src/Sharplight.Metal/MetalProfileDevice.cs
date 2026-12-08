using System.Globalization;
using System.Diagnostics;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;

namespace Sharplight.Metal;

/// <summary>
/// A compile-only Metal device for a <see cref="DeviceProfile"/>, the device of the portable stage
/// (<see cref="MetalProvider.CompilePortableAsync"/>): lowers segments and compiles their kernels to MSL exactly like a
/// <see cref="MetalDevice"/> with that profile, without a Mac or a GPU. Only the code tier is produced; the compiled segments
/// cannot run. Memory figures come from <see cref="DeviceProfile.TotalMemory"/> (plenty when unknown) so placement works as usual.
/// </summary>
internal sealed class MetalProfileDevice : IComputeDevice
{
    /// <summary>Memory assumed when the profile does not state it, so placement never runs out.</summary>
    private const long UnknownMemoryBytes = 1L << 40;

    private readonly MetalCodeGenerator _code;
    /// <summary>Records compilations that come without a model-level cache (graphs built in code) into the artifact store.</summary>
    private readonly CompilationArtifacts _ownArtifacts = new();

    public MetalProfileDevice(DeviceProfile profile, DeviceOptions options)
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
            PrefersGraphFrontEnds = true,
            ConcurrentWorkgroups = profile.ConcurrentWorkgroups,
            // As the live device reports it, so a package precompiled for this profile sizes its passes like the load on the Mac (#1262).
            PreferredPrefillRows = MetalDeviceProperties.PreferredPrefillRowsOf(profile.Kind),
            PlacementReserveBytes = MetalDeviceProperties.PlacementReserveBytesOf(profile.Kind),
            Capabilities = profile.Properties,
        };
        EnabledFeatures = DeviceFeatures.Effective(Info.Features, options.DisabledFeatures);
        _code = new MetalCodeGenerator(profile.MaxSharedMemory, EnabledFeatures,
            options.ResolveSubmissionBudgetMs(profile.SubmissionBudgetMs),
            options.ResolveConcurrentWorkgroups(profile.ConcurrentWorkgroups), 0,
            IntProperty(profile, "apple_family"), IntProperty(profile, MetalDeviceProperties.GpuCoresCapability), options.Storage);
        ArtifactStore = ArtifactStore.For(options);
        ArtifactTargets = [_code.CreateCodeTarget(Info.Provider)];
    }

    /// <summary>The non-negative integer property <paramref name="name"/> of <paramref name="profile"/>, 0 when it has none (profiles of known families, older profiles).</summary>
    private static int IntProperty(DeviceProfile profile, string name)
        => profile.Properties.TryGetValue(name, out var text) && int.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out int value) ? value : 0;

    /// <summary>The persistent artifact store this device's compilations consult and record into.</summary>
    public ArtifactStore? ArtifactStore { get; }

    /// <summary>The profile the device was opened for.</summary>
    public DeviceProfile Profile { get; }

    public DeviceInfo Info { get; }

    public IReadOnlySet<string> EnabledFeatures { get; }

    /// <summary>Only the code tier: binaries need the driver.</summary>
    public IReadOnlyList<ArtifactTarget> ArtifactTargets { get; }

    public long AvailableMemory => Info.TotalMemory;

    /// <summary>
    /// As on the profiled device: its <c>maxBufferLength</c> (<c>max_buffer_bytes</c>, recorded by profiles of a live device), so precompiling
    /// splits the same weights the device's own loads split (#758). Known-family profiles leave it out (one code tier for every device).
    /// </summary>
    public long LargestWeightBuffer
        => long.TryParse(Profile.Properties.GetValueOrDefault("max_buffer_bytes"), System.Globalization.CultureInfo.InvariantCulture, out long max) && max > 0
            ? max : long.MaxValue;

    public OpSupport Supports(Node node) => GraphLowerer.Supports(node);

    /// <summary>Lowers the segment and waits for all its kernels; a kernel Slang rejects fails the compilation.</summary>
    /// <exception cref="KernelCompilationException">Slang rejected one of the kernels.</exception>
    public ICompiledSegment Compile(GraphSegment segment, CompileOptions options)
    {
        var cache = options.CacheFor?.Invoke(this) ?? _ownArtifacts.For(this);
        var program = _code.Lower(segment, this, options, cache, out var kernels);
        ActivationArenaLimit.Check(program, segment.Index, options, LargestWeightBuffer, Info.Name);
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
