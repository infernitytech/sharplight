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
    /// <summary>
    /// Stable identifier of the physical device across providers, so the same GPU exposed by several providers (Vulkan + CUDA, Metal +
    /// MoltenVK) is recognized (<see cref="PhysicalId"/>, <see cref="IsSamePhysicalDevice"/>); null when the provider has none. Canonical
    /// format (#1754): the identifier's bytes as uppercase hexadecimal digits without separators, e.g. the 16-byte device UUID as 32 digits
    /// (<c>0123456789ABCDEF0123456789ABCDEF</c>; NVIDIA's Vulkan <c>deviceUUID</c> and CUDA's <c>cuDeviceGetUuid</c> are the same bytes).
    /// Providers emit this format; <see cref="NormalizeUuid"/> brings other spellings (dashed GUIDs, nvidia-smi's <c>GPU-</c> prefix,
    /// lowercase) to it.
    /// </summary>
    public string? Uuid { get; init; }

    /// <summary>
    /// The key of the physical device: the canonical <see cref="Uuid"/> (<see cref="NormalizeUuid"/>), else <c>provider:index</c>. Devices
    /// of different providers with the same key are one physical device (one GPU, one memory) and count once. An all-zero UUID (some
    /// Vulkan drivers and software renderers report <c>000…0</c>) is no identity and counts as none (#1825).
    /// </summary>
    public string PhysicalId => NormalizeUuid(Uuid) is { } uuid && !IsAllZero(uuid) ? uuid : $"{Provider}:{Index}";

    private static bool IsAllZero(string uuid) => uuid.All(digit => digit == '0');

    /// <summary>Whether <paramref name="other"/> is the same physical device (the same <see cref="PhysicalId"/>), possibly through another provider.</summary>
    /// <param name="other">The other device.</param>
    public bool IsSamePhysicalDevice(DeviceInfo other)
    {
        ArgumentNullException.ThrowIfNull(other);
        return PhysicalId == other.PhysicalId;
    }

    /// <summary>
    /// <paramref name="uuid"/> in the canonical <see cref="Uuid"/> format: without surrounding whitespace, braces, a <c>GPU-</c> prefix and
    /// dashes, uppercase when what remains is hexadecimal; other identifiers (no hex digits only) are returned trimmed but otherwise
    /// unchanged; null when null or blank.
    /// </summary>
    /// <param name="uuid">The identifier, e.g. <c>01234567-89ab-cdef-0123-456789abcdef</c> or <c>GPU-01234567-...</c>.</param>
    public static string? NormalizeUuid(string? uuid)
    {
        if (string.IsNullOrWhiteSpace(uuid))
        {
            return null;
        }

        string text = uuid.Trim();
        string hex = text.Trim('{', '}');
        if (hex.StartsWith("GPU-", StringComparison.OrdinalIgnoreCase))
        {
            hex = hex[4..];
        }

        hex = hex.Replace("-", "", StringComparison.Ordinal);
        return hex.Length > 0 && hex.All(char.IsAsciiHexDigit) ? hex.ToUpperInvariant() : text;
    }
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
    /// Work a model can run either on the host or as a small graph on its devices — speech recognizers' log-mel front end
    /// (<see cref="Tasks.AudioFeatureExtraction.Auto"/>), the folding trunk of protein structure predictors — takes the graph when this is
    /// the model's first device. Providers set it where such graphs are measured faster than the host's tuned code (#817 CUDA, #1170 Metal,
    /// #1546 discrete Vulkan GPUs); integrated, virtual and CPU devices leave it false. Core decides by this flag, never by provider name.
    /// </summary>
    public bool PrefersGraphFrontEnds { get; init; }

    /// <summary>
    /// The device runs in another process, usually on another machine, with hardware of its own (a provider whose devices are remote
    /// segment hosts, such as Sharplight Server's segment workers): the stages of a pipeline placed over it and other devices execute
    /// concurrently, and only boundary values travel between them. Schedulers use it to decide how many decode micro-batches overlap;
    /// placement treats the device like any other. False for every in-process provider.
    /// </summary>
    public bool IsRemote { get; init; }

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
