using System.Diagnostics;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;

namespace Sharplight.Cuda;

/// <summary>
/// A compile-only CUDA device for a <see cref="DeviceProfile"/>, the device of the portable stage (<see cref="CudaProvider.CompilePortableAsync"/>):
/// lowers segments and compiles their kernels to PTX exactly like a <see cref="CudaDevice"/> with that profile, without a GPU or driver
/// (NVRTC is needed). Only the code tier is produced; the compiled segments cannot run. Memory figures come from
/// <see cref="DeviceProfile.TotalMemory"/> (plenty when unknown) so placement works as usual.
/// </summary>
internal sealed class CudaProfileDevice : IComputeDevice
{
    /// <summary>Memory assumed when the profile does not state it, so placement never runs out.</summary>
    private const long UnknownMemoryBytes = 1L << 40;

    private readonly CudaCodeGenerator _code;
    /// <summary>Records compilations that come without a model-level cache (graphs built in code) into the artifact store.</summary>
    private readonly CompilationArtifacts _ownArtifacts = new();

    /// <param name="profile">The profile.</param>
    /// <param name="options">Device options.</param>
    /// <param name="archCubins">
    /// Also produce the architecture's binary tier (<see cref="CudaCodeGenerator.CreateArchCubinTarget"/>): NVRTC compiles every kernel
    /// to a cubin for <c>sm_XY</c> as well, recorded as <c>cubin-arch/&lt;hash&gt;</c> in the compilation's cache.
    /// </param>
    /// <exception cref="ArgumentException">The profile's code target is not <c>ptx_XY</c>.</exception>
    public CudaProfileDevice(DeviceProfile profile, DeviceOptions options, bool archCubins = false)
    {
        if (!CudaCodeGenerator.TryParseCodeTarget(profile.CodeTarget, out int computeCapability))
        {
            throw new ArgumentException($"Code target '{profile.CodeTarget}' is not a CUDA target (ptx_XY).", nameof(profile));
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
        _code = new CudaCodeGenerator(computeCapability, profile.MaxSharedMemory, EnabledFeatures,
            options.ResolveSubmissionBudgetMs(profile.SubmissionBudgetMs),
            options.ResolveConcurrentWorkgroups(profile.ConcurrentWorkgroups), CudaCodeGenerator.ComputeUnitsOf(profile.Properties), archCubins, options.Storage);
        ArtifactStore = ArtifactStore.For(options);
        ArchCubinTarget = archCubins
            ? CudaCodeGenerator.CreateArchCubinTarget(Info.Provider, computeCapability, NvrtcTranslator.NvrtcVersion is { } nvrtc ? "nvrtc-" + nvrtc : null)
            : null;
        ArtifactTargets = ArchCubinTarget is null ? [_code.CreateCodeTarget(Info.Provider)] : [_code.CreateCodeTarget(Info.Provider), ArchCubinTarget];
    }

    /// <summary>The architecture's binary tier this device produces, or null when it produces only the code tier.</summary>
    public ArtifactTarget? ArchCubinTarget { get; }

    /// <summary>The persistent artifact store this device's compilations consult and record into.</summary>
    public ArtifactStore? ArtifactStore { get; }

    /// <summary>The profile the device was opened for.</summary>
    public DeviceProfile Profile { get; }

    public DeviceInfo Info { get; }

    public IReadOnlySet<string> EnabledFeatures { get; }

    /// <summary>The code tier, and the architecture's cubins when the device was created for them (driver cubins need the driver).</summary>
    public IReadOnlyList<ArtifactTarget> ArtifactTargets { get; }

    public long AvailableMemory => Info.TotalMemory;

    public OpSupport Supports(Node node) => GraphLowerer.Supports(node);

    /// <summary>Lowers the segment and waits for all its kernels; a kernel Slang or NVRTC rejects fails the compilation.</summary>
    /// <exception cref="KernelCompilationException">Slang or NVRTC rejected one of the kernels.</exception>
    public ICompiledSegment Compile(GraphSegment segment, CompileOptions options)
    {
        var cache = options.CacheFor?.Invoke(this) ?? _ownArtifacts.For(this);
        if (ArchCubinTarget is not null && cache is not null)
        {
            cache = new ArchCubinCache(cache);
        }

        var program = _code.Lower(segment, this, options, cache, out var kernels);
        var stopwatch = Stopwatch.StartNew();
        try
        {
            Task.WaitAll([.. kernels.Select(k => k.CodeTask)]);
        }
        catch (AggregateException e)
        {
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(e.InnerExceptions[0]).Throw();
        }

        if (ArchCubinTarget is not null && cache is not null)
        {
            RecordArchCubins(kernels, cache);
        }

        if (DiagnosticSwitches.LoadTiming)
        {
            Console.Error.WriteLine($"[load] kernels segment {segment.Index}: waited {stopwatch.ElapsedMilliseconds} ms for {kernels.Count} kernels; slang {SlangCompiler.Statistics}");
        }

        return new CompileOnlySegment(segment, program.Launches.Count);
    }

    public DeviceProfile CreateProfile() => Profile;

    /// <summary>
    /// Records the cubin of every kernel that has none in <paramref name="cache"/> yet: NVRTC compiled it next to the PTX
    /// (<see cref="NvrtcTranslator.ArchCubins"/>), since <see cref="ArchCubinCache"/> serves no PTX without its cubin.
    /// </summary>
    /// <exception cref="KernelCompilationException">A kernel has neither a stored cubin nor one NVRTC compiled (it was not translated here).</exception>
    private void RecordArchCubins(IReadOnlyList<CompiledKernel> kernels, ICompilationCache cache)
    {
        var compiled = _code.Translator.ArchCubins!;
        foreach (var kernel in kernels)
        {
            var code = kernel.Code;
            string key = CudaCodeGenerator.ArchCubinKeyPrefix + kernel.CacheKey;
            if (LibraryKernel.TryParse(code, out _, out _) || cache.TryGet(key, out _))
            {
                continue;
            }

            if (!compiled.TryGetValue(NvrtcTranslator.ArchCubinKey(code), out var cubin))
            {
                throw new KernelCompilationException($"Kernel {kernel.Name}:{kernel.EntryPoint} ({kernel.CacheKey}) has no {CudaCodeGenerator.ArchOf(_code.ComputeCapability)} cubin.");
            }

            cache.Put(key, cubin);
        }
    }

    /// <summary>Nothing to release: the device holds no driver objects.</summary>
    public void Dispose()
    {
    }
}
