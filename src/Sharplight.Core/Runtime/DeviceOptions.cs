using Sharplight.Storage;

namespace Sharplight.Runtime;

/// <summary>Options when opening a device.</summary>
public sealed class DeviceOptions
{
    /// <summary>Max bytes of device memory the runtime may use (null = most of the free memory).</summary>
    public long? MemoryBudget { get; set; }
    /// <summary>
    /// Directory of the persistent compilation cache (null = the artifact store of <see cref="Storage"/>; see
    /// <see cref="ArtifactStore.DirectoryFor"/>).
    /// </summary>
    public string? KernelCacheDirectory { get; set; }
    /// <summary>
    /// The storage layout the device keeps its caches in (compiled kernels unless <see cref="KernelCacheDirectory"/> is set, extracted shader
    /// sources, temporary files of driver caches); null = the layout of this process.
    /// </summary>
    public StorageLayout? Storage { get; set; }
    /// <summary>
    /// Use the persistent compilation cache (compiled kernels and driver pipeline caches kept across processes). Default true; hosts
    /// switch it off to never read or write cache files.
    /// </summary>
    public bool UseCompilationCache { get; set; } = true;
    /// <summary>
    /// Features (see <see cref="DeviceFeatures"/>) the device must not use, even if detected. Disabled
    /// features are not enabled in the driver at all (e.g. no extension is requested).
    /// </summary>
    public ISet<string> DisabledFeatures { get; set; } = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
    /// <summary>
    /// Caps on the device's memory below the hardware's (device heap, host-visible device memory, largest allocation, pinned host
    /// memory), combined with the <c>SHARPLIGHT_LIMIT_*</c> environment variables; see <see cref="DeviceMemoryLimits"/>.
    /// </summary>
    public DeviceMemoryLimits MemoryLimits { get; } = new();
    /// <summary>
    /// Collect the statistics of the activations entering the products of every model compiled on the device
    /// (<see cref="Runtime.MatMulInputStatistics"/>, llama-imatrix's importance matrix): CPU, Vulkan, CUDA and Metal devices.
    /// Null (default): no collection, no extra work. GPU devices accumulate on the device; call
    /// <see cref="Runtime.MatMulInputStatistics.Flush"/> before reading the entries.
    /// </summary>
    public MatMulInputStatistics? MatMulInputStatistics { get; set; }
    /// <summary>
    /// CPU devices: worker threads of the CPU kernels, or null for the provider's default (<c>CpuProviderOptions.Threads</c>, else the
    /// feature toggle <c>SHARPLIGHT_CPU_THREADS</c>, else one per logical processor). The kernels' thread count is process-wide: the CPU
    /// device opened last sets it. Other providers ignore it.
    /// </summary>
    public int? Threads { get; set; }
    /// <summary>
    /// The longest stretch of GPU work handed to the device in one submission (see <see cref="DeviceInfo.SubmissionBudgetMs"/>), or null for
    /// the budget the provider detected (the process override <c>SHARPLIGHT_SUBMISSION_BUDGET_MS</c> applies then). <see cref="TimeSpan.Zero"/>
    /// turns the splitting off; negative values count as zero.
    /// </summary>
    public TimeSpan? SubmissionBudget { get; set; }
    /// <summary>
    /// The number of workgroups the device runs at once, a hint for kernels that size their grid by it (see
    /// <see cref="DeviceInfo.ConcurrentWorkgroups"/>), or null for the value the provider detected (the process override
    /// <c>SHARPLIGHT_CONCURRENT_WORKGROUPS</c> applies then); negative values count as zero.
    /// </summary>
    public int? ConcurrentWorkgroups { get; set; }
    /// <summary>
    /// Vulkan devices: the subgroup size the kernels are specialized for and the pipelines pinned to, or null for the driver's default. A
    /// diagnostic (#748) to run the kernels of another GPU class (e.g. 32 on RADV, whose default is 64); it must be a power of two within the
    /// device's range and needs <see cref="DeviceFeatures.SubgroupSizeControl"/>, or the open fails. HIP devices and profiles: the
    /// subgroup size the kernels are lowered for, 32 (the default) or 64 on CDNA (AMD Instinct wave64: native 64-lane wave operations
    /// instead of two logical 32-lane warps per wavefront, #2077). Other providers ignore it.
    /// </summary>
    public int? SubgroupSize { get; set; }
    /// <summary>
    /// Vulkan devices: the workgroup (shared) memory in bytes kernels may use, capped at the device's limit, or null for the limit. A
    /// diagnostic (#748) to mirror a GPU class with less shared memory (e.g. 16384 for PowerVR). Other providers ignore it.
    /// </summary>
    public int? MaxSharedMemoryBytes { get; set; }

    /// <summary>
    /// The submission budget in milliseconds of the device: <paramref name="detected"/> unless <see cref="SubmissionBudget"/> or, without it,
    /// <c>SHARPLIGHT_SUBMISSION_BUDGET_MS</c> overrides it (negative values clamp to 0).
    /// </summary>
    /// <param name="detected">The budget the provider detected for the device.</param>
    internal double ResolveSubmissionBudgetMs(double detected)
        => SubmissionBudget is { } budget ? Math.Max(0, budget.TotalMilliseconds)
            : Runtime.FeatureToggles.ReadDouble("SHARPLIGHT_SUBMISSION_BUDGET_MS") is { } ms ? Math.Max(0, ms) : detected;

    /// <summary>
    /// The concurrent-workgroup hint of the device: <paramref name="detected"/> unless <see cref="ConcurrentWorkgroups"/> or, without it,
    /// <c>SHARPLIGHT_CONCURRENT_WORKGROUPS</c> overrides it (negative values clamp to 0).
    /// </summary>
    /// <param name="detected">The hint the provider detected for the device.</param>
    internal int ResolveConcurrentWorkgroups(int detected)
        => ConcurrentWorkgroups is { } workgroups ? Math.Max(0, workgroups)
            : Runtime.FeatureToggles.ReadInt("SHARPLIGHT_CONCURRENT_WORKGROUPS") is { } value ? Math.Max(0, value) : detected;
}
