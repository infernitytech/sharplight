using System.Diagnostics;
using System.Globalization;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Storage;

namespace Sharplight.Vulkan;

/// <summary>
/// Everything Vulkan code generation depends on (subgroup size, shared memory, enabled features, submission budget): lowers
/// segments and compiles their kernels to SPIR-V, and describes the resulting code tier. Shared by the opened device
/// (<see cref="VulkanDevice"/>) and the compile-only device of a profile (<see cref="VulkanProfileDevice"/>), so both produce the
/// same kernels, cache keys and code-tier descriptor for the same profile.
/// </summary>
internal sealed class SpirvCodeGenerator
{
    /// <summary>Artifact kind of the code tier.</summary>
    public const string CodeKind = "spirv";

    public SpirvCodeGenerator(int subgroupSize, long maxSharedMemory, IReadOnlySet<string> enabledFeatures, double submissionBudgetMs, int concurrentWorkgroups,
        int computeUnits, bool crossWorkgroupFences, int maxWorkgroupThreads, StorageLayout? storage = null)
    {
        ConcurrentWorkgroups = concurrentWorkgroups;
        ComputeUnits = computeUnits;
        CrossWorkgroupFences = crossWorkgroupFences;
        MaxWorkgroupThreads = maxWorkgroupThreads;
        SubgroupSize = subgroupSize;
        MaxSharedMemory = maxSharedMemory;
        EnabledFeatures = enabledFeatures;
        SubmissionBudgetMs = submissionBudgetMs;
        // Without shaderFloat16 the half <-> float conversions must not declare the Float16 capability (#746).
        Compiler = new SlangCompiler(null, storage)
        {
            SpirvWithoutFloat16 = !enabledFeatures.Contains(DeviceFeatures.Float16),
            MissingCompilerHint = MissingCompilerHint,
        };
    }

    /// <summary>
    /// What to do about a kernel that is missing where there is no kernel compiler (Android, #798): precompile the model for the device's
    /// class (<see cref="VulkanMobileProfiles"/>) or on such a device.
    /// </summary>
    internal static string MissingCompilerHint { get; } =
        "Without a kernel compiler the Vulkan provider runs only precompiled kernels: precompile the model for this GPU's class, e.g. " +
        $"`sharplight-convert precompile <model>.slm --profile vulkan:{string.Join("|", VulkanMobileProfiles.All.Select(c => c.Id))}` " +
        "(or a profile exported from the device) with the context length and slots it is loaded with (--ctx, --slots: kernels depend on them), " +
        "and load the .slm; GGUF, ONNX and Hugging Face files need the compiler.";

    /// <summary>The Slang profile of every kernel (<c>spirv_1_6</c>).</summary>
    public static string CodeTarget => SlangCompiler.TargetProfile(ShaderTarget.SpirV);

    public int SubgroupSize { get; }

    public long MaxSharedMemory { get; }

    /// <summary>Detected features minus the device-level disables.</summary>
    public IReadOnlySet<string> EnabledFeatures { get; }

    /// <summary>Effective submission budget in ms (0 = unlimited).</summary>
    public double SubmissionBudgetMs { get; }

    /// <summary>See <see cref="DeviceInfo.ConcurrentWorkgroups"/>.</summary>
    public int ConcurrentWorkgroups { get; }

    /// <summary>See <see cref="LoweringOptions.ComputeUnits"/>.</summary>
    public int ComputeUnits { get; }

    /// <summary>See <see cref="LoweringOptions.CrossWorkgroupFences"/>.</summary>
    public bool CrossWorkgroupFences { get; }

    /// <summary>See <see cref="LoweringOptions.MaxWorkgroupThreads"/>.</summary>
    public int MaxWorkgroupThreads { get; }

    /// <summary>
    /// Most threads of a workgroup recorded in a device's capabilities or a profile's properties (<c>max_workgroup_threads</c>); 1024, the
    /// limit of desktop drivers, if absent (profiles recorded before the property).
    /// </summary>
    public static int MaxWorkgroupThreadsOf(IReadOnlyDictionary<string, string> properties)
        => properties.TryGetValue("max_workgroup_threads", out var v) && int.TryParse(v, NumberStyles.Integer, CultureInfo.InvariantCulture, out int threads) ? threads : 1024;

    /// <summary>Compute units recorded in a device's capabilities or a profile's properties (<c>compute_units</c>), 0 if absent.</summary>
    public static int ComputeUnitsOf(IReadOnlyDictionary<string, string> properties)
        => properties.TryGetValue("compute_units", out var v) && int.TryParse(v, NumberStyles.Integer, CultureInfo.InvariantCulture, out int units) ? units : 0;

    /// <summary>
    /// Whether a device's capabilities or a profile's properties (<c>cross_workgroup_fences</c>) allow handing results between the
    /// workgroups of a dispatch; true if absent (profiles recorded before the property).
    /// </summary>
    public static bool CrossWorkgroupFencesOf(IReadOnlyDictionary<string, string> properties)
        => !properties.TryGetValue("cross_workgroup_fences", out var v) || !bool.TryParse(v, out bool fences) || fences;

    public SlangCompiler Compiler { get; }

    /// <summary>
    /// The code tier: SPIR-V kernels (<c>kernel/*</c>), content addressed, so any stored set for the same SPIR-V target may be
    /// consulted; the other descriptor keys record what the set was generated for.
    /// </summary>
    public ArtifactTarget CreateCodeTarget(string provider) => new(
        new Dictionary<string, string>
        {
            [ArtifactDescriptorKeys.Provider] = provider,
            [ArtifactDescriptorKeys.Tier] = ArtifactTiers.Code,
            [ArtifactDescriptorKeys.Kind] = CodeKind,
            [ArtifactDescriptorKeys.Target] = CodeTarget,
            [ArtifactDescriptorKeys.Subgroup] = SubgroupSize.ToString(CultureInfo.InvariantCulture),
            [ArtifactDescriptorKeys.SharedMemory] = MaxSharedMemory.ToString(CultureInfo.InvariantCulture),
            [ArtifactDescriptorKeys.Features] = string.Join(",", EnabledFeatures.Order(StringComparer.Ordinal)),
            [ArtifactDescriptorKeys.Compiler] = SlangCompiler.CompilerId,
        },
        [ArtifactDescriptorKeys.Target],
        [SlangCompiler.KernelKeyPrefix]);

    /// <summary>
    /// Lowers <paramref name="segment"/> for <paramref name="device"/>; its kernels may still be compiling when this returns
    /// (see <see cref="CompiledKernel.Code"/>).
    /// </summary>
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
            Target = ShaderTarget.SpirV,
            SubgroupSize = SubgroupSize,
            MaxSharedMemory = MaxSharedMemory,
            Features = options.FeaturesFor(device),
            Compile = options,
            SubmissionBudgetMs = SubmissionBudgetMs,
            ConcurrentWorkgroups = ConcurrentWorkgroups,
            ComputeUnits = ComputeUnits,
            CrossWorkgroupFences = CrossWorkgroupFences,
            MaxWorkgroupThreads = MaxWorkgroupThreads,
            MatMulInputStatistics = (device as VulkanDevice)?.Options.MatMulInputStatistics,
            Cache = cache,
        });
        // Variants of different launches often share one kernel.
        kernels = [.. program.Launches.Concat(program.ResetLaunches).SelectMany(l => l.Variants).Select(v => v.Kernel).DistinctBy(k => k.CacheKey)];
        if (DiagnosticSwitches.TimingLog(options) is { } timingLog)
        {
            timingLog($"[load] lower segment {segment.Index}: {stopwatch.ElapsedMilliseconds} ms ({program.Launches.Count} launches, {program.Buffers.Count} buffers)");
        }

        return program;
    }

    /// <summary>The profile of a device with these code generation settings.</summary>
    public DeviceProfile CreateProfile(DeviceInfo info, IReadOnlyDictionary<string, string> properties) => new()
    {
        Provider = info.Provider,
        Name = info.Name,
        Vendor = info.Vendor,
        Kind = info.Kind,
        TotalMemory = info.TotalMemory,
        CodeTarget = CodeTarget,
        SubgroupSize = SubgroupSize,
        MaxSharedMemory = MaxSharedMemory,
        Features = [.. EnabledFeatures.Order(StringComparer.Ordinal)],
        SubmissionBudgetMs = SubmissionBudgetMs,
        ConcurrentWorkgroups = ConcurrentWorkgroups,
        Properties = properties,
    };
}
