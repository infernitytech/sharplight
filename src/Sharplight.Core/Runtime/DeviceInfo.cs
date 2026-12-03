namespace Sharplight.Runtime;

/// <summary>A device an <see cref="IExecutionProvider"/> can run on.</summary>
public sealed record DeviceInfo
{
    /// <summary>Name of the <see cref="IExecutionProvider"/> that reported the device.</summary>
    public required string Provider { get; init; }
    /// <summary>Provider-local index (stable for the process lifetime).</summary>
    public required int Index { get; init; }
    /// <summary>Device name as reported by the driver.</summary>
    public required string Name { get; init; }
    /// <summary>Device class.</summary>
    public required DeviceKind Kind { get; init; }
    /// <summary>Device-local memory in bytes (system RAM for CPU devices).</summary>
    public long TotalMemory { get; init; }
    /// <summary>Vendor name; empty when unknown.</summary>
    public string Vendor { get; init; } = "";
    /// <summary>Driver version string; empty when unknown.</summary>
    public string Driver { get; init; } = "";
    /// <summary>Stable identifier across providers (e.g. PCI bus id / device UUID) so the same GPU
    /// exposed by several providers (Vulkan + CUDA) can be recognized.</summary>
    public string? Uuid { get; init; }
    /// <summary>
    /// Optional hardware/driver features detected on this device, using provider-neutral names from
    /// <see cref="DeviceFeatures"/>. Providers only use a feature when it is detected AND not disabled
    /// via <see cref="DeviceOptions.DisabledFeatures"/> / <see cref="CompileOptions.DisabledFeatures"/>;
    /// otherwise they fall back to portable code paths.
    /// </summary>
    public IReadOnlySet<string> Features { get; init; } = new HashSet<string>();
    /// <summary>
    /// Longest stretch of GPU work (ms) the runtime should hand to the device without letting it go idle and be
    /// scheduled again; 0 = no limit. Devices that also drive a display or share memory with the host (integrated GPUs)
    /// can stall, be reset by a watchdog or lose the device when one submission runs for seconds, so a provider splits
    /// long executions (large prefill batches, big vision encodes) into submissions of about this duration.
    /// Overridable per device with <see cref="DeviceOptions.SubmissionBudget"/>
    /// and process-wide with the environment variable <c>SHARPLIGHT_SUBMISSION_BUDGET_MS</c> (0 turns it off).
    /// </summary>
    public double SubmissionBudgetMs { get; init; }

    /// <summary>
    /// Workgroups (of about 256 threads) the device runs at the same time: a sizing hint for kernels that split work to fill the
    /// device (split-K GEMMs); 0 = unknown, sized for a large discrete GPU. Providers derive it from the compute units and the
    /// threads each keeps resident (<see cref="ConcurrentWorkgroupsOf"/>) where the driver reports both.
    /// </summary>
    public int ConcurrentWorkgroups { get; init; }

    /// <summary>
    /// Rows per forward pass beyond which larger prompt passes no longer prefill measurably faster on this device, so an automatic
    /// choice of the rows per pass (<see cref="Llm.LlmModel.BatchTokens"/> with <see cref="Tasks.TaskLoadOptions.MaxBatchTokens"/> 0) stays at
    /// or below it instead of holding the larger activations only because they fit; 0 = no preference (the largest that fits). Providers
    /// report it from their measurements, for example Metal on unified memory, where the activations share RAM with the system (#1262).
    /// </summary>
    public int PreferredPrefillRows { get; init; }

    /// <summary>
    /// Device memory a placement on this device keeps free when the load sets no reserve (<see cref="Tasks.TaskLoadOptions.DeviceReserveBytes"/>):
    /// the activation arena's first part, segment I/O, library workspaces and driver allocations the plan does not count; 0 = no estimate
    /// (<see cref="PlacementOptions.DefaultDeviceReserveBytes"/>, 1 GiB). Providers report less where their allocations beyond the plan are
    /// measured to be smaller, for example Metal on unified memory, whose budget (<c>recommendedMaxWorkingSetSize</c>) already leaves the
    /// system its headroom and which has no library workspaces (#1297).
    /// </summary>
    public long PlacementReserveBytes { get; init; }

    /// <summary>
    /// <see cref="ConcurrentWorkgroups"/> of a device with <paramref name="computeUnits"/> compute units (SMs, CUs) that keep
    /// <paramref name="threadsPerComputeUnit"/> threads resident each: 256-thread workgroups per unit times units; 0 when either is unknown.
    /// </summary>
    /// <param name="computeUnits">Compute units of the device; 0 = unknown.</param>
    /// <param name="threadsPerComputeUnit">Threads one unit keeps resident at most; 0 = unknown.</param>
    public static int ConcurrentWorkgroupsOf(long computeUnits, long threadsPerComputeUnit)
        => computeUnits > 0 && threadsPerComputeUnit > 0
            ? (int)Math.Min(int.MaxValue, computeUnits * Math.Max(1, threadsPerComputeUnit / 256))
            : 0;
    /// <summary>Provider-specific informational details (API version, raw extension info, limits, ...).</summary>
    public IReadOnlyDictionary<string, string> Capabilities { get; init; } = new Dictionary<string, string>();

    /// <inheritdoc/>
    public override string ToString() => $"{Provider}:{Index} {Name} ({Kind}, {TotalMemory / (1024 * 1024)} MiB)";
}
