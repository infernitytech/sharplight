using System.Diagnostics;
using System.Globalization;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Storage;

namespace Sharplight.Metal;

/// <summary>
/// Everything Metal code generation depends on (SIMD width, threadgroup memory, enabled features): lowers segments with the shared
/// <see cref="GraphLowerer"/> and compiles their Slang kernels to the Metal Shading Language, and describes the resulting code tier.
/// Shared by the opened device (<see cref="MetalDevice"/>) and the compile-only device of a profile (<see cref="MetalProfileDevice"/>).
/// </summary>
internal sealed class MetalCodeGenerator
{
    /// <summary>Artifact kind of the code tier (MSL source per kernel).</summary>
    public const string CodeKind = "msl";

    /// <summary>Threads per SIMD-group of every Apple GPU, the subgroup size the kernels are specialized for.</summary>
    public const int SimdWidth = 32;

    /// <summary>
    /// Code generation settings; <paramref name="appleFamily"/> is the GPU's <c>MTLGPUFamilyApple*</c> generation (0: unknown), which picks the
    /// matvec layout (<see cref="MetalMatvecTuning"/>), <paramref name="gpuCores"/> its core count (0: unknown, see <see cref="LoweringOptions.GpuCores"/>).
    /// </summary>
    public MetalCodeGenerator(long maxSharedMemory, IReadOnlySet<string> enabledFeatures, double submissionBudgetMs, int concurrentWorkgroups, int computeUnits,
        int appleFamily, int gpuCores, StorageLayout? storage = null)
    {
        Matvec = MetalMatvecTuning.For(appleFamily);
        MaxSharedMemory = maxSharedMemory;
        EnabledFeatures = enabledFeatures;
        SubmissionBudgetMs = submissionBudgetMs;
        ConcurrentWorkgroups = concurrentWorkgroups;
        ComputeUnits = computeUnits;
        GpuCores = gpuCores;
        Compiler = new SlangCompiler(null, storage);
    }

    /// <summary>The Slang profile of every kernel (<c>metal</c>).</summary>
    public static string CodeTarget => SlangCompiler.TargetProfile(ShaderTarget.Metal);

    public long MaxSharedMemory { get; }

    /// <summary>The single-row matvec choices of the GPU family (#1051).</summary>
    public MatvecTuning Matvec { get; }

    public IReadOnlySet<string> EnabledFeatures { get; }

    public double SubmissionBudgetMs { get; }

    public int ConcurrentWorkgroups { get; }

    public int ComputeUnits { get; }

    /// <summary>GPU cores, 0 when unknown (<see cref="LoweringOptions.GpuCores"/>).</summary>
    public int GpuCores { get; }

    public SlangCompiler Compiler { get; }

    /// <summary>
    /// The code tier: MSL kernels (<c>kernel/*</c>), content addressed like the SPIR-V ones of the Vulkan provider, and the metallibs
    /// compiled from them where precompilation had the Metal toolchain (<c>metallib/*</c>, same hashes; <see cref="MetalLibraries"/>).
    /// </summary>
    public ArtifactTarget CreateCodeTarget(string provider) => new(
        new Dictionary<string, string>
        {
            [ArtifactDescriptorKeys.Provider] = provider,
            [ArtifactDescriptorKeys.Tier] = ArtifactTiers.Code,
            [ArtifactDescriptorKeys.Kind] = CodeKind,
            [ArtifactDescriptorKeys.Target] = CodeTarget,
            [ArtifactDescriptorKeys.Subgroup] = SimdWidth.ToString(CultureInfo.InvariantCulture),
            [ArtifactDescriptorKeys.SharedMemory] = MaxSharedMemory.ToString(CultureInfo.InvariantCulture),
            [ArtifactDescriptorKeys.Features] = string.Join(",", EnabledFeatures.Order(StringComparer.Ordinal)),
            [ArtifactDescriptorKeys.Compiler] = SlangCompiler.CompilerId,
        },
        [ArtifactDescriptorKeys.Target],
        [SlangCompiler.KernelKeyPrefix, MetalLibraries.KeyPrefix]);

    /// <summary>Lowers <paramref name="segment"/>; its kernels may still be compiling when this returns.</summary>
    /// <param name="segment">The segment.</param>
    /// <param name="device">The device compiling (for the per-compilation feature set).</param>
    /// <param name="options">Model-level compile options.</param>
    /// <param name="cache">Model-level compilation cache, or <see langword="null"/>.</param>
    /// <param name="kernels">The distinct kernels of the program, in launch order.</param>
    public KernelProgram Lower(GraphSegment segment, IComputeDevice device, CompileOptions options, ICompilationCache? cache, out IReadOnlyList<CompiledKernel> kernels)
    {
        var stopwatch = Stopwatch.StartNew();
        var program = GraphLowerer.Lower(segment, Compiler, new LoweringOptions
        {
            Target = ShaderTarget.Metal,
            SubgroupSize = SimdWidth,
            MaxSharedMemory = MaxSharedMemory,
            Features = options.FeaturesFor(device),
            Compile = options,
            SubmissionBudgetMs = SubmissionBudgetMs,
            ConcurrentWorkgroups = ConcurrentWorkgroups,
            ComputeUnits = ComputeUnits,
            GpuCores = GpuCores,
            CrossWorkgroupFences = false,
            Matvec = Matvec,
            SymmetricZeroBlocks = DiagnosticSwitches.SymmetricZeroBlocks,
            Cache = cache,
            MatMulInputStatistics = (device as MetalDevice)?.Options.MatMulInputStatistics,
        });
        kernels = [.. program.Launches.Concat(program.ResetLaunches).SelectMany(l => l.Variants).Select(v => v.Kernel).DistinctBy(k => k.CacheKey)];
        if (DiagnosticSwitches.TimingLog(options) is { } timingLog)
        {
            timingLog($"[load] lower segment {segment.Index}: {stopwatch.ElapsedMilliseconds} ms ({program.Launches.Count} launches, {program.Buffers.Count} buffers)");
        }

        return program;
    }

    /// <summary>The profile of a device with these code generation settings.</summary>
    public DeviceProfile CreateProfile(DeviceInfo info, IReadOnlyDictionary<string, string> properties)
        => CreateProfile(info, MaxSharedMemory, EnabledFeatures, SubmissionBudgetMs, ConcurrentWorkgroups, properties);

    /// <summary>
    /// The profile of a device whose code generator would have these settings, without creating one (the known families of
    /// <see cref="MetalProvider.CreateKnownProfile"/>); equal to <see cref="CreateProfile(DeviceInfo, IReadOnlyDictionary{string, string})"/>
    /// of such a generator.
    /// </summary>
    public static DeviceProfile CreateProfile(DeviceInfo info, long maxSharedMemory, IReadOnlySet<string> enabledFeatures, double submissionBudgetMs,
        int concurrentWorkgroups, IReadOnlyDictionary<string, string> properties) => new()
    {
        Provider = info.Provider,
        Name = info.Name,
        Vendor = info.Vendor,
        Kind = info.Kind,
        TotalMemory = info.TotalMemory,
        CodeTarget = CodeTarget,
        SubgroupSize = SimdWidth,
        MaxSharedMemory = maxSharedMemory,
        Features = [.. enabledFeatures.Order(StringComparer.Ordinal)],
        SubmissionBudgetMs = submissionBudgetMs,
        ConcurrentWorkgroups = concurrentWorkgroups,
        Properties = properties,
    };
}
