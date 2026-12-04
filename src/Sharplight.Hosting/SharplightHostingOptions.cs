using System.Text.Json.Serialization;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Hosting;

/// <summary>
/// What a <see cref="IModelHostManager"/> hosts and its memory and lifetime policy: the models, the defaults they fall back to, the memory kept free
/// on every device, a total budget and the resident model limit (least recently used idle models are evicted first). Configure through
/// <c>services.AddSharplightHosting(...)</c> in code or from configuration (<c>AddSharplightHosting(configuration.GetSection("hosting"))</c>, which
/// reads the JSON form of docs/hosting.md, e.g. from a JSON file added to the configuration); <see cref="ModelHostingJson"/> reads and writes the
/// JSON form for tools.
/// </summary>
public sealed class SharplightHostingOptions
{
    /// <summary>
    /// Device memory kept free for other applications on every device, in bytes (JSON <c>reserve</c>: a number or <c>"2G"</c>), or null (default)
    /// for each device's own figure (<see cref="ReserveFor"/>: the provider's <see cref="DeviceInfo.PlacementReserveBytes"/>, e.g. 512 MiB on
    /// unified-memory Metal, else 1 GiB).
    /// </summary>
    [JsonPropertyName("reserve")]
    [JsonConverter(typeof(NullableMemorySizeJsonConverter))]
    public long? ReserveBytes { get; set; }

    /// <summary>
    /// The memory kept free on a device: <see cref="ReserveBytes"/> when set, else the device's <see cref="DeviceInfo.PlacementReserveBytes"/>
    /// when its provider reports one, else <see cref="PlacementOptions.DefaultDeviceReserveBytes"/> (1 GiB). Fit planning, the automatic
    /// placement, split weights and <see cref="DeviceStatus.ReserveBytes"/> use it, as the engine's own loads do (#1297, #1333).
    /// </summary>
    /// <param name="device">The device, or null for a pool that is no device of this machine (the default then).</param>
    /// <returns>Bytes.</returns>
    public long ReserveFor(DeviceInfo? device)
        => ReserveBytes ?? (device?.PlacementReserveBytes is > 0 and var reported ? reported : PlacementOptions.DefaultDeviceReserveBytes);

    /// <summary>Upper bound on the memory used on each GPU, in bytes (JSON <c>budget</c>: a number or <c>"20G"</c>); null = what the driver reports as available.</summary>
    [JsonPropertyName("budget")]
    [JsonConverter(typeof(NullableMemorySizeJsonConverter))]
    public long? BudgetBytes { get; set; }

    /// <summary>
    /// Which memory <see cref="IModelHostManager.PlanFit(Runtime.ModelFootprint, Fit.FitPlacement?)"/> counts as usable when the placement names no
    /// mode: <c>installed</c> (default: the devices' capacity, the whole RAM / VRAM where nothing else is known) or <c>available</c> (only what is free
    /// now; see <see cref="Fit.FitMemoryMode"/>).
    /// </summary>
    [JsonConverter(typeof(JsonStringEnumConverter<Fit.FitMemoryMode>))]
    public Fit.FitMemoryMode FitMemory { get; set; }

    /// <summary>At most this many models resident at once (0 = no limit); loading another evicts the least recently used idle one.</summary>
    public int MaxLoadedModels { get; set; }

    /// <summary>
    /// Ask the registered <see cref="IHostedModelResolver"/> for names that are not registered (on-demand models, e.g. every model of a
    /// local store), and list the models it knows up front. On-demand models always load on their first request.
    /// </summary>
    public bool OnDemand { get; set; }

    /// <summary>
    /// Threads of the CPU kernels (<see cref="Runtime.DeviceOptions.Threads"/> of the CPU device the host opens, shared by every model on it and
    /// by CPU offload); null = the engine's default (one per logical processor, or the toggle <c>SHARPLIGHT_CPU_THREADS</c>). Process-wide.
    /// </summary>
    public int? CpuThreads { get; set; }

    /// <summary>Device features no model may use (see <c>DeviceFeatures</c>); for fallback testing and broken drivers.</summary>
    public List<string> DisabledFeatures { get; set; } = [];

    /// <summary>
    /// Feature toggles of the process (switch name, with or without the <c>SHARPLIGHT_</c> prefix, and value; see
    /// <c>Sharplight.Runtime.FeatureToggles</c>), applied before any device opens; they take precedence over the environment variables of
    /// the same names. JSON / configuration: <c>"featureToggles": { "NO_DUAL": "1" }</c>.
    /// </summary>
    public Dictionary<string, string> FeatureToggles { get; set; } = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>
    /// The tuning keys of the models that do not set their own (the same keys as a model entry: <see cref="HostedModelTuning"/>), e.g. the device,
    /// context length, slots, <see cref="HostedModelTuning.Lazy"/> and <see cref="HostedModelTuning.IdleTimeout"/> of every model.
    /// </summary>
    public HostedModelTuning Defaults { get; set; } = new();

    /// <summary>The models, in registration order (the first chat model is the default one).</summary>
    public List<HostedModelOptions> Models { get; set; } = [];

    /// <summary>
    /// Wipe pooled buffers when they go back to the pool (#1517, docs/api/buffers.md): <c>AddSharplightHosting</c> registers a <see cref="BufferPool"/>
    /// (unless the application registered its own) that hosted models (<see cref="TaskLoadOptions.BufferPool"/>), the audio file encoders and the
    /// server's per-request buffers rent from. True makes it an <see cref="ArrayBufferPool"/> with <see cref="ArrayBufferPool.ClearOnReturn"/>, so one
    /// request's audio, images or embeddings do not stay in memory handed to the next tenant (results are always overwritten whole, so this guards
    /// against memory dumps, not against other requests); false (default) uses <see cref="BufferPool.Shared"/>. JSON / configuration:
    /// <c>"clearBuffersOnReturn": true</c>.
    /// </summary>
    public bool ClearBuffersOnReturn { get; set; }

    /// <summary>
    /// Exit the process with this code once a device loss needs a process restart (<see cref="ModelHost.RestartRequired"/>, #744: CUDA after a
    /// sticky error), so that systemd (<c>Restart=on-failure</c>) or Kubernetes starts it again; null (default) keeps serving, with the models of
    /// that device failing every request (HTTP 503 <c>device_lost</c>) and the health endpoints reporting <c>restart_required</c>. The exit
    /// follows <see cref="RestartExitDelay"/> after the loss, so that the failing requests are answered first.
    /// JSON / configuration: <c>"restartExitCode": 75</c>.
    /// </summary>
    public int? RestartExitCode { get; set; }

    /// <summary>
    /// Time between a loss that needs a restart and the exit of <see cref="RestartExitCode"/> (default 3 s). JSON: a number of seconds, or a span
    /// such as <c>"500ms"</c> or <c>"00:00:03"</c>.
    /// </summary>
    [JsonConverter(typeof(SecondsTimeSpanJsonConverter))]
    public TimeSpan RestartExitDelay { get; set; } = TimeSpan.FromSeconds(3);

    /// <summary>Receives load, unload and eviction messages (default: the <c>ILogger</c> of the manager when logging is registered).</summary>
    [JsonIgnore]
    public Action<string>? Log { get; set; }

    /// <summary>Adjusts the load options of each model before it loads (progress reporting, logging, compilation artifacts, ...).</summary>
    [JsonIgnore]
    public Action<HostedModelSettings, TaskLoadOptions>? ConfigureLoad { get; set; }

    /// <summary>Adjusts the options of each chat model before it loads (request callbacks, speculators, service options, ...).</summary>
    [JsonIgnore]
    public Action<HostedModelSettings, ChatModelOptions>? ConfigureChat { get; set; }
}
