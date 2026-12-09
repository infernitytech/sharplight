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

    /// <summary>
    /// Lanes per subgroup the kernels are lowered for by default: RDNA's wave32, a logical half wavefront on CDNA's wave64 (hip_compat.h).
    /// CDNA can also lower for its whole 64-lane wavefront (<see cref="SupportsSubgroupSize"/>, wave64_hip.slang, #2077).
    /// </summary>
    public const int DefaultSubgroupSize = 32;

    private const string CodeTargetPrefix = "hsaco_";

    /// <param name="architecture">The gfx architecture.</param>
    /// <param name="maxSharedMemory">LDS per block.</param>
    /// <param name="enabledFeatures">The enabled device features.</param>
    /// <param name="submissionBudgetMs">The submission budget in ms.</param>
    /// <param name="concurrentWorkgroups">Workgroups resident at once.</param>
    /// <param name="computeUnits">Compute units.</param>
    /// <param name="subgroupSize">The subgroup size the kernels are lowered for (<see cref="SupportsSubgroupSize"/>).</param>
    /// <param name="storage">The storage layout of the kernel library, or null for the one of this process.</param>
    /// <exception cref="ArgumentException">The architecture does not run subgroups of <paramref name="subgroupSize"/> lanes.</exception>
    public HipCodeGenerator(string architecture, long maxSharedMemory, IReadOnlySet<string> enabledFeatures, double submissionBudgetMs,
        int concurrentWorkgroups, int computeUnits, int subgroupSize = DefaultSubgroupSize, StorageLayout? storage = null)
    {
        if (!SupportsSubgroupSize(architecture, subgroupSize))
        {
            throw new ArgumentException($"{architecture} lowers for subgroups of 32 lanes{(HipDeviceProperties.IsCdna(architecture) ? " or 64 lanes (its wavefront)" : "")}, not {subgroupSize}.", nameof(subgroupSize));
        }

        Architecture = architecture;
        SubgroupSize = subgroupSize;
        MaxSharedMemory = maxSharedMemory;
        EnabledFeatures = FeaturesFor(enabledFeatures, subgroupSize);
        SubmissionBudgetMs = submissionBudgetMs;
        ConcurrentWorkgroups = concurrentWorkgroups;
        ComputeUnits = computeUnits;
        Translator = new HiprtcTranslator(architecture);
        Compiler = new SlangCompiler(Translator, storage);
    }

    /// <summary>
    /// True when kernels can be lowered for <paramref name="subgroupSize"/>-lane subgroups on <paramref name="architecture"/>: 32 everywhere
    /// (RDNA's wave32; two logical warps per wavefront on CDNA), 64 on CDNA (the whole wavefront: wave64_hip.slang's wave operations).
    /// </summary>
    public static bool SupportsSubgroupSize(string architecture, int subgroupSize)
        => subgroupSize == DefaultSubgroupSize || (subgroupSize == 64 && HipDeviceProperties.IsCdna(architecture));

    /// <summary>
    /// The features kernels lowered for <paramref name="subgroupSize"/>-lane subgroups may use: all of <paramref name="features"/> at 32 lanes;
    /// at 64 (CDNA's whole wavefront, #2077) without the cooperative-matrix features, whose fragments are 32-lane ones (cuda_mma.slang,
    /// multiplied by MFMA for the two logical warps of a wavefront, hip_mfma.slang, #2392).
    /// </summary>
    public static IReadOnlySet<string> FeaturesFor(IReadOnlySet<string> features, int subgroupSize)
    {
        if (subgroupSize == DefaultSubgroupSize || !HipDeviceProperties.MatrixFeatures.Any(features.Contains))
        {
            return features;
        }

        var result = new HashSet<string>(features, StringComparer.OrdinalIgnoreCase);
        result.ExceptWith(HipDeviceProperties.MatrixFeatures);
        return result;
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

    /// <summary>Lanes per subgroup the kernels are lowered for (the lowering's <c>SG</c>).</summary>
    public int SubgroupSize { get; }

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
            [ArtifactDescriptorKeys.Subgroup] = SubgroupSize.ToString(CultureInfo.InvariantCulture),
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
            SubgroupSize = SubgroupSize,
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
        double submissionBudgetMs, int concurrentWorkgroups, IReadOnlyDictionary<string, string> properties, int subgroupSize = DefaultSubgroupSize) => new()
    {
        Provider = info.Provider,
        Name = info.Name,
        Vendor = info.Vendor,
        Kind = info.Kind,
        TotalMemory = info.TotalMemory,
        CodeTarget = CodeTargetOf(architecture),
        SubgroupSize = subgroupSize,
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
