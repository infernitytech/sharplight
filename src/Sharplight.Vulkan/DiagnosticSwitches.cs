using System.Globalization;
using Sharplight.Runtime;

namespace Sharplight.Vulkan;

/// <summary>
/// Every <c>SHARPLIGHT_*</c> feature toggle (<see cref="Sharplight.Runtime.FeatureToggles"/>: options objects or environment variables) read by the Vulkan project. All of them are diagnostics; the defaults
/// are the shipped behavior.
/// <list type="bullet">
/// <item><c>SHARPLIGHT_VK_VALIDATION=1</c>: enable the Khronos validation layer (GPU-assisted validation is configured
/// through the layer's own environment variables).</item>
/// <item><c>SHARPLIGHT_VK_PROFILE=1|2</c>: record per-dispatch GPU timestamps and accumulate them in
/// <see cref="VulkanSegment.ProfileData"/>; <c>2</c> additionally splits the entries by kernel entry point.</item>
/// <item><c>SHARPLIGHT_VK_PIPELINE_STATS=1</c>: print the driver's statistics of every compute pipeline (registers, shared
/// memory, spills where the driver reports them) to stderr, through VK_KHR_pipeline_executable_properties.</item>
/// <item><c>SHARPLIGHT_VK_TRACE=1</c>: log every command buffer recording and submission to stderr.</item>
/// <item><c>SHARPLIGHT_VK_NO_BARRIERS=1</c>: drop inter-dispatch barriers (wrong results) to measure their cost.</item>
/// <item><c>SHARPLIGHT_VK_REORDER=0</c>: record launches in program order instead of filling each barrier batch with later
/// independent launches (<see cref="Shaders.Lowering.HazardTracker.Order(System.Collections.Generic.IReadOnlyList{Shaders.Lowering.KernelLaunch}, Shaders.Lowering.Bindings, bool)"/>).</item>
/// <item><c>SHARPLIGHT_VK_MAX_LAUNCHES=n</c>: record only the first <c>n</c> launches (bisecting a faulting kernel).</item>
/// <item><c>SHARPLIGHT_VK_LIST_LAUNCHES=1</c>: print each recorded launch.</item>
/// <item><c>SHARPLIGHT_VK_SPIRV_PORTABILITY=0</c>: on portability-subset devices (MoltenVK), create pipelines from the
/// kernels as compiled instead of applying <see cref="SpirvPortability.Rewrite"/>; <c>=all</c> applies the rewrite on
/// every device (to check the rewritten kernels on a native driver).</item>
/// <item><c>SHARPLIGHT_VK_PIPELINE_CACHE=store|memory|off</c>: overrides where the driver pipeline cache lives (<see cref="PipelineCacheMode"/>;
/// default store, memory on MoltenVK).</item>
/// <item><c>SHARPLIGHT_VK_PORTABILITY_FAST_MATH=1</c>: on macOS, keep MoltenVK's default Metal fast math instead of turning it off
/// at instance creation.</item>
/// <item><c>SHARPLIGHT_LOAD_TIMING=1</c>: print load-phase timings (pipeline creation, upload) to stderr.</item>
/// <item><c>SHARPLIGHT_SUBMISSION_BUDGET_MS=ms</c>: overrides the per-device submission budget (0 disables slicing); the
/// <c>submission_budget_ms</c> device setting wins over it.</item>
/// <item><c>SHARPLIGHT_VK_BUDGET_ESTIMATE=0</c>: with a submission budget, measure every new run shape in its own calibration (#2870) instead
/// of planning it from the nearest measured shape of the same segment and refining that plan from the real run (#2900).</item>
/// <item><c>SHARPLIGHT_CONCURRENT_WORKGROUPS=n</c>: overrides the per-device workgroup sizing hint
/// (<see cref="Runtime.DeviceInfo.ConcurrentWorkgroups"/>; 0 sizes for a large GPU); the <c>concurrent_workgroups</c> device setting wins over it.</item>
/// <item><c>SHARPLIGHT_VK_DEVICES=i[,j...]</c>: list only the Vulkan devices with these enumeration indices (pins a process
/// to some GPUs of a multi-GPU machine).</item>
/// <item><c>SHARPLIGHT_VK_WORKAROUNDS=0</c>: ignore the per-driver workaround table (<see cref="VulkanDriverWorkarounds"/>).</item>
/// </list>
/// </summary>
internal static class DiagnosticSwitches
{
    /// <summary>Enables the validation layer for instances created afterwards (process override of <see cref="VulkanProviderOptions.EnableValidation"/>).</summary>
    public static bool Validation { get; } = IsSet("SHARPLIGHT_VK_VALIDATION");

    /// <summary>True when per-dispatch profiling is on by default (<c>SHARPLIGHT_VK_PROFILE</c> is 1 or 2).</summary>
    public static bool Profile { get; } = Read("SHARPLIGHT_VK_PROFILE") is "1" or "2";

    /// <summary>True when profile entries are keyed by kernel entry point too (<c>SHARPLIGHT_VK_PROFILE=2</c>).</summary>
    public static bool ProfileDetail { get; } = Read("SHARPLIGHT_VK_PROFILE") == "2";

    /// <summary>Prints pipeline statistics as pipelines are created.</summary>
    public static bool PipelineStats { get; } = IsSet("SHARPLIGHT_VK_PIPELINE_STATS");

    /// <summary>Logs command buffer recording and submission.</summary>
    public static bool Trace { get; } = IsSet("SHARPLIGHT_VK_TRACE");

    /// <summary>Drops barriers between dispatches (results become wrong).</summary>
    public static bool NoBarriers { get; } = IsSet("SHARPLIGHT_VK_NO_BARRIERS");

    /// <summary>True when recording may move independent launches into earlier barrier batches.</summary>
    public static bool ReorderLaunches { get; } = ReadBool("SHARPLIGHT_VK_REORDER") is not false;

    /// <summary>Number of launches recorded per command buffer; <see cref="int.MaxValue"/> records all.</summary>
    public static int MaxLaunches { get; } = ReadInt("SHARPLIGHT_VK_MAX_LAUNCHES") is { } max ? max : int.MaxValue;

    /// <summary>Prints each recorded launch.</summary>
    public static bool ListLaunches { get; } = IsSet("SHARPLIGHT_VK_LIST_LAUNCHES");

    /// <summary>True when kernels for portability-subset devices get <see cref="SpirvPortability.Rewrite"/> (the default).</summary>
    public static bool PortabilityRewrite { get; } = Read("SHARPLIGHT_VK_SPIRV_PORTABILITY") != "0";

    /// <summary>True when MoltenVK's fast math is turned off on macOS (the default; <c>SHARPLIGHT_VK_PORTABILITY_FAST_MATH=1</c> keeps it).</summary>
    public static bool PortabilityStrictMath { get; } = ReadBool("SHARPLIGHT_VK_PORTABILITY_FAST_MATH") is not true;

    /// <summary>True when <see cref="SpirvPortability.Rewrite"/> applies on every device (<c>SHARPLIGHT_VK_SPIRV_PORTABILITY=all</c>).</summary>
    public static bool PortabilityRewriteAll { get; } = Read("SHARPLIGHT_VK_SPIRV_PORTABILITY") == "all";

    /// <summary>The driver pipeline cache mode of <c>SHARPLIGHT_VK_PIPELINE_CACHE</c>, or null for the device's default.</summary>
    public static PipelineCacheMode? PipelineCache { get; } = Read("SHARPLIGHT_VK_PIPELINE_CACHE") switch
    {
        "store" => PipelineCacheMode.Store,
        "memory" => PipelineCacheMode.Memory,
        "off" => PipelineCacheMode.Off,
        _ => null,
    };

    /// <summary>Prints load-phase timings.</summary>
    public static bool LoadTiming { get; } = FeatureToggles.ReadBool("SHARPLIGHT_LOAD_TIMING") == true;

    /// <summary>
    /// Where a compilation's [load] / [stream] lines go (#1105): the load's <see cref="CompileOptions.TimingLog"/> when it asks for them
    /// (<see cref="Sharplight.Tasks.TaskLoadOptions.LoadTiming"/>), otherwise standard error with <c>SHARPLIGHT_LOAD_TIMING</c>, otherwise null.
    /// </summary>
    internal static Action<string>? TimingLog(CompileOptions? options) => options?.TimingLog ?? (LoadTiming ? StandardError : null);

    private static readonly Action<string> StandardError = line => Console.Error.WriteLine(line);

    /// <summary>
    /// True when a budgeted segment plans a new run shape from the nearest measured one (the default, #2900); <c>SHARPLIGHT_VK_BUDGET_ESTIMATE=0</c>
    /// calibrates every new shape.
    /// </summary>
    public static bool BudgetEstimate { get; } = ReadBool("SHARPLIGHT_VK_BUDGET_ESTIMATE") is not false;

    /// <summary>True when <see cref="VulkanDriverWorkarounds"/> apply (the default; <c>SHARPLIGHT_VK_WORKAROUNDS=0</c> turns the table off).</summary>
    public static bool DriverWorkarounds { get; } = ReadBool("SHARPLIGHT_VK_WORKAROUNDS") is not false;

    /// <summary>The Vulkan enumeration indices listed by <c>SHARPLIGHT_VK_DEVICES</c> (fallback of <see cref="VulkanProviderOptions.VisibleDevices"/>), or null to list every device.</summary>
    public static IReadOnlySet<int>? VisibleDevices { get; } = ParseIndices(Read("SHARPLIGHT_VK_DEVICES"));

    private static IReadOnlySet<int>? ParseIndices(string? text)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return null;
        }

        var set = new HashSet<int>();
        foreach (var part in text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            if (int.TryParse(part, NumberStyles.Integer, CultureInfo.InvariantCulture, out int index))
            {
                set.Add(index);
            }
        }
        return set;
    }

    private static string? Read(string name) => FeatureToggles.Read(name);
    private static bool? ReadBool(string name) => FeatureToggles.ReadBool(name);
    private static int? ReadInt(string name) => FeatureToggles.ReadInt(name);

    private static bool IsSet(string name) => ReadBool(name) is true;
}
