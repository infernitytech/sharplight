using System.Diagnostics;
using System.Globalization;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Storage;

namespace Sharplight.Hip;

/// <summary>
/// Everything HIP code generation depends on (architecture, LDS, enabled features): lowers segments with the shared
/// <see cref="GraphLowerer"/> and compiles their Slang kernels to code objects (Slang to CUDA C++, hiprtc to the architecture's ISA),
/// and describes the resulting code tier. The lowering sees the HIP target (<see cref="ShaderTarget.HipCode"/>), so the CUDA-only
/// choices (hand-written CUDA C++ kernels, PTX tile rules) stay off; the kernels' CUDA C++ forms (<c>SL_TARGET_CUDA</c>) compile
/// through <see cref="HipPrelude"/>.
/// </summary>
internal sealed class HipCodeGenerator
{
    /// <summary>Portable code format and artifact kind of the code tier (a code object per kernel).</summary>
    public const string CodeFormat = "hsaco";

    /// <summary>Lanes per subgroup the kernels are lowered for: RDNA's wave32, a logical half wavefront on CDNA's wave64 (hip_compat.h).</summary>
    public const int WarpSize = 32;

    private const string CodeTargetPrefix = "hsaco_";

    /// <param name="architecture">The gfx architecture.</param>
    /// <param name="maxSharedMemory">LDS per block.</param>
    /// <param name="enabledFeatures">The enabled device features.</param>
    /// <param name="submissionBudgetMs">The submission budget in ms.</param>
    /// <param name="concurrentWorkgroups">Workgroups resident at once.</param>
    /// <param name="computeUnits">Compute units.</param>
    /// <param name="storage">The storage layout of the kernel library, or null for the one of this process.</param>
    public HipCodeGenerator(string architecture, long maxSharedMemory, IReadOnlySet<string> enabledFeatures, double submissionBudgetMs,
        int concurrentWorkgroups, int computeUnits, StorageLayout? storage = null)
    {
        Architecture = architecture;
        MaxSharedMemory = maxSharedMemory;
        EnabledFeatures = enabledFeatures;
        SubmissionBudgetMs = submissionBudgetMs;
        ConcurrentWorkgroups = concurrentWorkgroups;
        ComputeUnits = computeUnits;
        Translator = new HiprtcTranslator(architecture);
        Compiler = new SlangCompiler(Translator, storage);
    }

    /// <summary>The code target of an architecture (<c>hsaco_gfx1100</c>).</summary>
    public static string CodeTargetOf(string architecture) => CodeTargetPrefix + architecture;

    /// <summary>Parses a code target written by <see cref="CodeTargetOf"/> into its architecture (an RDNA or CDNA one, see <see cref="HipDeviceProperties.IsSupported"/>).</summary>
    public static bool TryParseCodeTarget(string? codeTarget, out string architecture)
    {
        architecture = "";
        if (codeTarget is null || !codeTarget.StartsWith(CodeTargetPrefix, StringComparison.Ordinal)
            || !HipDeviceProperties.IsSupported(codeTarget[CodeTargetPrefix.Length..]))
        {
            return false;
        }

        architecture = codeTarget[CodeTargetPrefix.Length..];
        return true;
    }

    public string Architecture { get; }

    public string CodeTarget => CodeTargetOf(Architecture);

    public long MaxSharedMemory { get; }

    public IReadOnlySet<string> EnabledFeatures { get; }

    public double SubmissionBudgetMs { get; }

    public int ConcurrentWorkgroups { get; }

    public int ComputeUnits { get; }

    public HiprtcTranslator Translator { get; }

    public SlangCompiler Compiler { get; }

    /// <summary>The code tier: a code object per kernel (<c>kernel/*</c>), content addressed like the PTX of the CUDA provider.</summary>
    public ArtifactTarget CreateCodeTarget(string provider) => new(
        new Dictionary<string, string>
        {
            [ArtifactDescriptorKeys.Provider] = provider,
            [ArtifactDescriptorKeys.Tier] = ArtifactTiers.Code,
            [ArtifactDescriptorKeys.Kind] = CodeFormat,
            [ArtifactDescriptorKeys.Target] = CodeTarget,
            [ArtifactDescriptorKeys.Subgroup] = WarpSize.ToString(CultureInfo.InvariantCulture),
            [ArtifactDescriptorKeys.SharedMemory] = MaxSharedMemory.ToString(CultureInfo.InvariantCulture),
            [ArtifactDescriptorKeys.Features] = string.Join(",", EnabledFeatures.Order(StringComparer.Ordinal)),
            [ArtifactDescriptorKeys.Compiler] = SlangCompiler.CompilerId + "+" + Translator.Id,
        },
        [ArtifactDescriptorKeys.Target],
        [SlangCompiler.KernelKeyPrefix]);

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
            Target = ShaderTarget.HipCode,
            SubgroupSize = WarpSize,
            MaxSharedMemory = MaxSharedMemory,
            Features = options.FeaturesFor(device),
            Compile = options,
            SubmissionBudgetMs = SubmissionBudgetMs,
            ConcurrentWorkgroups = ConcurrentWorkgroups,
            ComputeUnits = ComputeUnits,
            AlignedVectorAccess = true,
            Cache = cache,
        });
        kernels = [.. program.Launches.Concat(program.ResetLaunches).Concat(program.PlacementAlternatives.SelectMany(a => a))
            .SelectMany(l => l.Variants).Select(v => v.Kernel).DistinctBy(k => k.CacheKey)];
        if (options.EffectiveTimingLog is { } timingLog)
        {
            timingLog($"[load] lower segment {segment.Index}: {stopwatch.ElapsedMilliseconds} ms ({program.Launches.Count} launches, {program.Buffers.Count} buffers)");
        }

        return program;
    }

    /// <summary>
    /// The profile of a device whose generator would be built with these settings, without building one: the profile of a live device
    /// and of a known GPU model (<see cref="HipProvider.CreateKnownProfile"/>) both come from here.
    /// </summary>
    public static DeviceProfile CreateProfile(DeviceInfo info, string architecture, long maxSharedMemory, IReadOnlySet<string> enabledFeatures,
        double submissionBudgetMs, int concurrentWorkgroups, IReadOnlyDictionary<string, string> properties) => new()
    {
        Provider = info.Provider,
        Name = info.Name,
        Vendor = info.Vendor,
        Kind = info.Kind,
        TotalMemory = info.TotalMemory,
        CodeTarget = CodeTargetOf(architecture),
        SubgroupSize = WarpSize,
        MaxSharedMemory = maxSharedMemory,
        Features = [.. enabledFeatures.Order(StringComparer.Ordinal)],
        SubmissionBudgetMs = submissionBudgetMs,
        ConcurrentWorkgroups = concurrentWorkgroups,
        Properties = properties,
    };

    /// <summary>The compute units a device or profile reports in its capabilities, or 0.</summary>
    public static int ComputeUnitsOf(IReadOnlyDictionary<string, string> capabilities)
        => capabilities.TryGetValue("compute_units", out var text) && int.TryParse(text, CultureInfo.InvariantCulture, out int units) ? units : 0;
}
