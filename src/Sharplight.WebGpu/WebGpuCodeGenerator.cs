using System.Diagnostics;
using System.Globalization;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Storage;

namespace Sharplight.WebGpu;

/// <summary>
/// Everything WebGPU code generation depends on (subgroup size, storage buffer slots, workgroup memory, enabled features): lowers
/// segments with the shared <see cref="GraphLowerer"/> for <see cref="ShaderTarget.Wgsl"/> and compiles their Slang kernels to WGSL
/// (through <see cref="WgslSourceRewriter"/>'s pointer emulation), and describes the resulting code tier. WGSL is portable text: the
/// device's WebGPU implementation compiles it when the pipeline is created.
/// </summary>
internal sealed class WebGpuCodeGenerator
{
    /// <summary>Portable code format and artifact kind of the code tier (WGSL source per kernel).</summary>
    public const string CodeFormat = "wgsl";

    private const string CodeTargetPrefix = "wgsl_";

    /// <param name="subgroupSize">The subgroup size kernels are specialized for (the adapter's, which must be fixed).</param>
    /// <param name="bufferSlots">Storage buffer slots per kernel (bindings 1 to this many; binding 0 holds the parameters).</param>
    /// <param name="maxSharedMemory">Workgroup memory per workgroup.</param>
    /// <param name="maxWorkgroupThreads">Invocations per workgroup.</param>
    /// <param name="enabledFeatures">The enabled device features.</param>
    /// <param name="submissionBudgetMs">The submission budget in ms.</param>
    /// <param name="concurrentWorkgroups">Workgroups resident at once (0 when unknown).</param>
    /// <param name="storage">The storage layout of the kernel library, or null for the one of this process.</param>
    public WebGpuCodeGenerator(int subgroupSize, int bufferSlots, long maxSharedMemory, int maxWorkgroupThreads, IReadOnlySet<string> enabledFeatures,
        double submissionBudgetMs, int concurrentWorkgroups, StorageLayout? storage = null)
    {
        SubgroupSize = subgroupSize;
        BufferSlots = bufferSlots;
        MaxSharedMemory = maxSharedMemory;
        MaxWorkgroupThreads = maxWorkgroupThreads;
        EnabledFeatures = enabledFeatures;
        SubmissionBudgetMs = submissionBudgetMs;
        ConcurrentWorkgroups = concurrentWorkgroups;
        Compiler = new SlangCompiler(null, storage) { WgslBufferSlots = bufferSlots, MissingCompilerHint = MissingCompilerHint };
    }

    /// <summary>What a process without Slang must do to run a model on WebGPU (browser WebAssembly has no Slang).</summary>
    public const string MissingCompilerHint =
        "Load a package precompiled for this WebGPU device (sharplight-convert precompile <model>.slm --profile webgpu:<device>), or ship Slang's library with the application.";

    /// <summary>Most storage buffer slots a kernel uses (<c>wgsl_ptr.slang</c> declares 16).</summary>
    public const int MaxBufferSlots = 16;

    /// <summary>The code target of a subgroup size and slot count (<c>wgsl_sg32_s15</c>).</summary>
    public static string CodeTargetOf(int subgroupSize, int bufferSlots)
        => string.Create(CultureInfo.InvariantCulture, $"{CodeTargetPrefix}sg{subgroupSize}_s{bufferSlots}");

    /// <summary>Parses a code target written by <see cref="CodeTargetOf"/>.</summary>
    public static bool TryParseCodeTarget(string? codeTarget, out int subgroupSize, out int bufferSlots)
    {
        subgroupSize = 0;
        bufferSlots = 0;
        if (codeTarget is null || !codeTarget.StartsWith(CodeTargetPrefix + "sg", StringComparison.Ordinal))
        {
            return false;
        }

        var parts = codeTarget[(CodeTargetPrefix.Length + 2)..].Split("_s");
        return parts.Length == 2
            && int.TryParse(parts[0], NumberStyles.None, CultureInfo.InvariantCulture, out subgroupSize) && subgroupSize is >= 4 and <= 128
            && int.TryParse(parts[1], NumberStyles.None, CultureInfo.InvariantCulture, out bufferSlots) && bufferSlots is >= 1 and <= MaxBufferSlots;
    }

    public int SubgroupSize { get; }

    public int BufferSlots { get; }

    public string CodeTarget => CodeTargetOf(SubgroupSize, BufferSlots);

    public long MaxSharedMemory { get; }

    public int MaxWorkgroupThreads { get; }

    public IReadOnlySet<string> EnabledFeatures { get; }

    public double SubmissionBudgetMs { get; }

    public int ConcurrentWorkgroups { get; }

    public SlangCompiler Compiler { get; }

    /// <summary>The code tier: WGSL per kernel (<c>kernel/*</c>), content addressed.</summary>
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
            [ArtifactDescriptorKeys.Compiler] = SlangCompiler.CompilerId + "+" + WgslSourceRewriter.Version,
        },
        [ArtifactDescriptorKeys.Target],
        [SlangCompiler.KernelKeyPrefix]);

    /// <summary>Lowers <paramref name="segment"/>; its kernels may still be compiling when this returns.</summary>
    /// <param name="segment">The segment.</param>
    /// <param name="device">The device compiling (for the per-compilation feature set).</param>
    /// <param name="options">Model-level compile options.</param>
    /// <param name="cache">Model-level compilation cache, or <see langword="null"/>.</param>
    /// <param name="kernels">The distinct kernels of the program, in launch order.</param>
    public KernelProgram Lower(GraphSegment segment, IComputeDevice device, CompileOptions options, ICompilationCache? cache,
        out IReadOnlyList<CompiledKernel> kernels)
    {
        var stopwatch = Stopwatch.StartNew();
        var program = GraphLowerer.Lower(segment, Compiler, new LoweringOptions
        {
            Target = ShaderTarget.Wgsl,
            SubgroupSize = SubgroupSize,
            MaxSharedMemory = MaxSharedMemory,
            MaxWorkgroupThreads = MaxWorkgroupThreads,
            Features = options.FeaturesFor(device),
            Compile = options,
            SubmissionBudgetMs = SubmissionBudgetMs,
            ConcurrentWorkgroups = ConcurrentWorkgroups,
            // WGSL has no device-scope memory fences: workgroups of one dispatch do not hand results to each other.
            CrossWorkgroupFences = false,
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
    /// and of a known device both come from here.
    /// </summary>
    public static DeviceProfile CreateProfile(DeviceInfo info, int subgroupSize, int bufferSlots, long maxSharedMemory, IReadOnlySet<string> enabledFeatures,
        double submissionBudgetMs, int concurrentWorkgroups, IReadOnlyDictionary<string, string> properties) => new()
    {
        Provider = info.Provider,
        Name = info.Name,
        Vendor = info.Vendor,
        Kind = info.Kind,
        TotalMemory = info.TotalMemory,
        CodeTarget = CodeTargetOf(subgroupSize, bufferSlots),
        SubgroupSize = subgroupSize,
        MaxSharedMemory = maxSharedMemory,
        Features = [.. enabledFeatures.Order(StringComparer.Ordinal)],
        SubmissionBudgetMs = submissionBudgetMs,
        ConcurrentWorkgroups = concurrentWorkgroups,
        Properties = properties,
    };

    /// <summary>Invocations per workgroup a device or profile reports in its capabilities, or WebGPU's default limit (256).</summary>
    public static int WorkgroupThreadsOf(IReadOnlyDictionary<string, string> capabilities)
        => capabilities.TryGetValue("max_workgroup_invocations", out var text) && int.TryParse(text, CultureInfo.InvariantCulture, out int n) ? n : 256;
}
