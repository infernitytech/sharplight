using Sharplight.Llm.Serving.Hosting;

namespace Sharplight.Hosting;

/// <summary>
/// The effective settings of one hosted model, the resolved read-only form of <see cref="HostedModelTuning"/>: its <see cref="HostedModelOptions"/>
/// with every unset key taken from <see cref="SharplightHostingOptions.Defaults"/>, and every key unset there too from the built-in default.
/// What the loaders (<see cref="Loaders.IHostedModelLoaderFactory"/>) and the placement policy see.
/// </summary>
public sealed record HostedModelSettings
{
    /// <summary>The registered name.</summary>
    public required string Name { get; init; }

    /// <summary>Model file or directory.</summary>
    public required string Path { get; init; }

    /// <summary>What the model does.</summary>
    public required HostedModelKind Kind { get; init; }

    /// <summary>The task kind of a <see cref="HostedModelKind.TaskModel"/> model, the optional one of an embedding or reranker model (<see cref="HostedModelOptions.Task"/>), else null.</summary>
    public string? Task { get; init; }

    /// <summary>The device specification (<see cref="DeviceSpecifications"/>).</summary>
    public required string Device { get; init; }

    /// <summary>Context length per sequence.</summary>
    public required int ContextLength { get; init; }

    /// <summary>Maximum rows of one forward pass.</summary>
    public required int BatchTokens { get; init; }

    /// <summary>
    /// Concurrent sequences of a chat model (default 4); concurrent conversations of a speech-to-speech model or concurrent live transcriptions of a
    /// speech-recognition model (default 1: one conversation / recognizer client each over the shared weights,
    /// <see cref="Loaders.TaskKindClients.ClientCount(string, HostedModelSettings)"/>).
    /// </summary>
    public required int Slots { get; init; }

    /// <summary>Paged KV cache size in tokens, or null.</summary>
    public long? KvCacheTokens { get; init; }

    /// <summary>Element type of the KV cache, or null for the model's default.</summary>
    public string? KvCacheType { get; init; }

    /// <summary>Vision projector file, or null.</summary>
    public string? Projector { get; init; }

    /// <summary>Chat template file that replaces the model's own, or null.</summary>
    public string? ChatTemplate { get; init; }

    /// <summary>Whether JSON response formats append their instruction to the system prompt, or null for the library default (on).</summary>
    public bool? ResponseFormatHint { get; init; }

    /// <summary>Further files by role.</summary>
    public IReadOnlyDictionary<string, string> Auxiliary { get; init; } = new Dictionary<string, string>();

    /// <summary>Loads on its first request.</summary>
    public bool Lazy { get; init; }

    /// <summary>Never evicted and never unloaded when idle.</summary>
    public bool Pinned { get; init; }

    /// <summary>Layers that do not fit on the GPU run on the CPU.</summary>
    public bool CpuOffload { get; init; }

    /// <summary>The routed-expert settings (<see cref="Tasks.ExpertOptions.OnDisk"/> applies with <see cref="CpuOffload"/>).</summary>
    public Tasks.ExpertOptions Experts { get; init; } = new();

    /// <summary>Device features this model's compilations must not use (<see cref="HostedModelOptions.DisabledFeatures"/>).</summary>
    public IReadOnlyList<string> DisabledFeatures { get; init; } = [];

    /// <summary>Segment workers (<c>host:port</c>) that run the later pipeline stages on other machines; empty for none.</summary>
    public IReadOnlyList<string> Workers { get; init; } = [];

    /// <summary>Decode micro-batches (scheduler lanes) of a chat model; 1 for one, 0 automatic (<see cref="Llm.Serving.Hosting.ChatModelOptions.MicroBatches"/>).</summary>
    public int MicroBatches { get; init; }

    /// <summary>Precision of the products of f32-weight matmuls, convolutions and attention.</summary>
    public Runtime.MatrixPrecision MatrixPrecision { get; init; }

    /// <summary>Batch-invariant serving of a chat model (<see cref="Llm.LlmLoadOptions.BatchInvariant"/>).</summary>
    public bool BatchInvariant { get; init; }

    /// <summary>What loading an <c>.slm</c> package does with its stored graphs (<see cref="Models.AdapterOptions.PackageGraphs"/>).</summary>
    public Models.PackageGraphs PackageGraphs { get; init; }

    /// <summary>Where speech recognizers compute their log-mel features (<see cref="Tasks.TaskLoadOptions.AudioFeatureExtraction"/>).</summary>
    public Tasks.AudioFeatureExtraction AudioFeatureExtraction { get; init; } = Tasks.AudioFeatureExtraction.Auto;

    /// <summary>Prepare a task model's clients as part of its load (<see cref="Tasks.TaskLoadOptions.WarmUp"/>).</summary>
    public bool WarmUp { get; init; } = true;

    /// <summary>Speak a chat model's answers in its own voice when its speech models lie beside it (<see cref="Llm.Serving.Hosting.ChatModelOptions.OwnVoice"/>).</summary>
    public bool OwnVoice { get; init; } = true;

    /// <summary>Unload after it served nothing for this long, or null for never.</summary>
    public TimeSpan? IdleTimeout { get; init; }

    /// <summary>Waiting requests before new ones are refused.</summary>
    public int MaxQueue { get; init; }

    /// <summary>Prompt rows per step and sequence (0 = the step's rows).</summary>
    public int PrefillChunk { get; init; }

    /// <summary>Prefix caching on.</summary>
    public bool PrefixCache { get; init; } = true;

    /// <summary>Recurrent-state snapshots for prefix caching, or null for the default.</summary>
    public int? KvStateSnapshots { get; init; }

    /// <summary>Slots the window-sized KV pool is sized for, or null for all.</summary>
    public int? KvWindowSlots { get; init; }

    /// <summary>Token budget of one engine step, or null.</summary>
    public int? StepTokens { get; init; }

    /// <summary>Smallest token budget of the load-adaptive engine step, or null (the engine's default).</summary>
    public int? MinStepTokens { get; init; }

    /// <summary>The inter-token latency engine steps are bounded to while some sequence decodes, or null (off).</summary>
    public TimeSpan? MaxInterTokenLatency { get; init; }

    /// <summary>The relative step bound while some sequence decodes (multiple of the decode-only step), or null (the engine's default).</summary>
    public double? MaxStepStretch { get; init; }

    /// <summary>The longest gap a request's second token may be held for its wave to be prefilled, or null (off).</summary>
    public TimeSpan? MaxWaveHold { get; init; }

    /// <summary>How a paged KV cache admits requests when it runs short, or null (the engine's default: queue).</summary>
    public Llm.Serving.KvAdmissionPolicy? KvAdmission { get; init; }

    /// <summary>Prompt-lookup draft length (0 = off).</summary>
    public int NgramDraftTokens { get; init; }

    /// <summary>Multi-token-prediction draft length (0 = off).</summary>
    public int MtpDraftTokens { get; init; }

    /// <summary>Smallest confidence of a draft from a block drafter with a confidence head (0 = off).</summary>
    public float DraftMinConfidence { get; init; }

    /// <summary>Speculate only while at most this many sequences decode.</summary>
    public int SpeculationMaxBatch { get; init; }

    /// <summary>Text shown in listings.</summary>
    public string? Description { get; init; }

    /// <summary>Merges <paramref name="model"/> with <paramref name="defaults"/> and the built-in defaults.</summary>
    /// <param name="model">The model and its own tuning keys.</param>
    /// <param name="defaults">The host's defaults (<see cref="SharplightHostingOptions.Defaults"/>), or null for the built-in ones only.</param>
    /// <returns>The effective settings.</returns>
    /// <exception cref="ArgumentException">The model has no name or no path, or an expert read depth or prediction depth out of range.</exception>
    public static HostedModelSettings Resolve(HostedModelOptions model, HostedModelTuning? defaults = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        defaults ??= new HostedModelTuning();
        if (string.IsNullOrWhiteSpace(model.Name) || string.IsNullOrWhiteSpace(model.Path))
        {
            throw new ArgumentException($"Every hosted model needs a name and a path (got name '{model.Name}', path '{model.Path}').", nameof(model));
        }

        var experts = HostedExpertOptions.Resolve(model.Experts, defaults.Experts, model.Name);
        string? device = string.IsNullOrWhiteSpace(model.Device) ? defaults.Device : model.Device;
        var idle = model.IdleTimeout ?? defaults.IdleTimeout;
        return new HostedModelSettings
        {
            Name = model.Name,
            Path = model.Path,
            Kind = model.Kind,
            Task = model.Task,
            Device = string.IsNullOrWhiteSpace(device) ? DeviceSpecifications.Auto : device,
            ContextLength = model.ContextLength ?? defaults.ContextLength ?? 4096,
            BatchTokens = model.BatchTokens ?? defaults.BatchTokens ?? 0,
            Slots = Math.Max(1, model.Slots ?? defaults.Slots ?? (model.Kind == HostedModelKind.Chat ? 4 : 1)),
            KvCacheTokens = model.KvCacheTokens ?? defaults.KvCacheTokens,
            KvCacheType = model.KvCacheType ?? defaults.KvCacheType,
            Projector = model.Projector ?? defaults.Projector,
            ChatTemplate = model.ChatTemplate ?? defaults.ChatTemplate,
            ResponseFormatHint = model.ResponseFormatHint ?? defaults.ResponseFormatHint,
            Auxiliary = model.Auxiliary is { } auxiliary ? new Dictionary<string, string>(auxiliary, StringComparer.Ordinal) : new Dictionary<string, string>(),
            Lazy = model.Lazy ?? defaults.Lazy ?? false,
            Pinned = model.Pinned ?? defaults.Pinned ?? false,
            CpuOffload = model.CpuOffload ?? defaults.CpuOffload ?? false,
            Experts = experts,
            DisabledFeatures = model.DisabledFeatures is { } disabled ? [.. disabled] : [],
            Workers = model.Workers is { } workers ? [.. workers.Where(w => !string.IsNullOrWhiteSpace(w))] : [],
            MicroBatches = Math.Max(0, model.MicroBatches ?? defaults.MicroBatches ?? 0),
            MatrixPrecision = model.MatrixPrecision ?? defaults.MatrixPrecision ?? Runtime.MatrixPrecision.Strict,
            BatchInvariant = model.BatchInvariant ?? defaults.BatchInvariant ?? false,
            PackageGraphs = model.PackageGraphs ?? defaults.PackageGraphs ?? Models.PackageGraphs.Auto,
            AudioFeatureExtraction = model.AudioFeatureExtraction ?? defaults.AudioFeatureExtraction ?? Tasks.AudioFeatureExtraction.Auto,
            WarmUp = model.WarmUp ?? defaults.WarmUp ?? true,
            OwnVoice = model.OwnVoice ?? defaults.OwnVoice ?? true,
            IdleTimeout = idle > TimeSpan.Zero ? idle : null,
            MaxQueue = model.MaxQueue ?? defaults.MaxQueue ?? 64,
            PrefillChunk = model.PrefillChunk ?? defaults.PrefillChunk ?? 0,
            PrefixCache = model.PrefixCache ?? defaults.PrefixCache ?? true,
            KvStateSnapshots = model.KvStateSnapshots ?? defaults.KvStateSnapshots,
            KvWindowSlots = model.KvWindowSlots ?? defaults.KvWindowSlots,
            StepTokens = model.StepTokens ?? defaults.StepTokens,
            MinStepTokens = model.MinStepTokens ?? defaults.MinStepTokens,
            MaxInterTokenLatency = (model.MaxInterTokenLatency ?? defaults.MaxInterTokenLatency) is { } itl && itl > TimeSpan.Zero ? itl : null,
            MaxStepStretch = (model.MaxStepStretch ?? defaults.MaxStepStretch) is { } stretch && stretch >= 0 ? stretch : null,
            MaxWaveHold = (model.MaxWaveHold ?? defaults.MaxWaveHold) is { } hold && hold > TimeSpan.Zero ? hold : null,
            KvAdmission = model.KvAdmission ?? defaults.KvAdmission,
            NgramDraftTokens = model.NgramDraftTokens ?? defaults.NgramDraftTokens ?? 0,
            MtpDraftTokens = model.MtpDraftTokens ?? defaults.MtpDraftTokens ?? 0,
            DraftMinConfidence = model.DraftMinConfidence ?? defaults.DraftMinConfidence ?? 0,
            SpeculationMaxBatch = model.SpeculationMaxBatch ?? defaults.SpeculationMaxBatch ?? 16,
            Description = model.Description ?? model.Path,
        };
    }
}
