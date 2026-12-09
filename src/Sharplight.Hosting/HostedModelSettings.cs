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

    /// <summary>The longest input of a text embedder or reranker (<see cref="Tasks.TaskLoadOptions.MaxSequenceLength"/>), or null for the model's maximum.</summary>
    public int? MaxSequenceLength { get; init; }

    /// <summary>
    /// Requests of a chat model that run at the same time (default 1); concurrent conversations of a speech-to-speech model or concurrent live transcriptions of a
    /// speech-recognition model (default 1: one conversation / recognizer client each over the shared weights,
    /// <see cref="Loaders.TaskKindClients.ClientCount(string, HostedModelSettings)"/>).
    /// </summary>
    public required int Slots { get; init; }

    /// <summary>The requests a chat model runs at the same time (<see cref="HostedModelTuning.Slots"/>), or null when neither the model nor the defaults set it (the engine's own default).</summary>
    public int? ConcurrentRequests { get; init; }

    /// <summary>Paged KV cache size in tokens, or null.</summary>
    public long? KvCacheTokens { get; init; }

    /// <summary>Element type of the KV cache, or null for the model's default.</summary>
    public string? KvCacheType { get; init; }

    /// <summary>Vision projector file, or null.</summary>
    public string? Projector { get; init; }

    /// <summary>The compiled bound of one image's tokens of a vision chat model (<see cref="Llm.LlmLoadOptions.ImageTokens"/>), or null for the model's own budget.</summary>
    public int? ImageTokens { get; init; }

    /// <summary>The token budget of a vision chat model's <c>auto</c>-detail images (<see cref="Llm.Serving.Chat.ModelServiceOptions.DefaultImageTokens"/>), or null for the compiled bound.</summary>
    public int? DefaultImageTokens { get; init; }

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

    /// <summary>Precision of the products of f32-weight matmuls, convolutions and attention.</summary>
    public Runtime.MatrixPrecision MatrixPrecision { get; init; }

    /// <summary>Batch-invariant serving of a chat model (<see cref="Llm.LlmLoadOptions.BatchInvariant"/>).</summary>
    public bool BatchInvariant { get; init; }

    /// <summary>Overrides of the engine's performance defaults (<see cref="Tasks.TaskLoadOptions.Performance"/>).</summary>
    public Runtime.PerformanceOptions Performance { get; init; } = Runtime.PerformanceOptions.Default;

    /// <summary>What loading an <c>.slm</c> package does with its stored graphs (<see cref="Models.AdapterOptions.PackageGraphs"/>).</summary>
    public Models.PackageGraphs PackageGraphs { get; init; }

    /// <summary>Where speech recognizers compute their log-mel features (<see cref="Tasks.TaskLoadOptions.AudioFeatureExtraction"/>).</summary>
    public Tasks.AudioFeatureExtraction AudioFeatureExtraction { get; init; } = Tasks.AudioFeatureExtraction.Auto;

    /// <summary>Prepare a task model's clients as part of its load (<see cref="Tasks.TaskLoadOptions.WarmUp"/>).</summary>
    public bool WarmUp { get; init; } = true;

    /// <summary>Speak a chat model's answers in its own voice when its speech models lie beside it (<see cref="Llm.Serving.Hosting.ChatModelOptions.OwnVoice"/>).</summary>
    public bool OwnVoice { get; init; } = true;

    /// <summary>The longest a spoken answer holds the engine's steps for its first audio (<see cref="Llm.Serving.Chat.ModelServiceOptions.SpokenFirstAudioHold"/>), or null for the engine's default.</summary>
    public TimeSpan? SpokenFirstAudioHold { get; init; }

    /// <summary>Unload after it served nothing for this long, or null for never.</summary>
    public TimeSpan? IdleTimeout { get; init; }

    /// <summary>Waiting requests before new ones are refused.</summary>
    public int MaxQueue { get; init; }

    /// <summary>Text shown in listings.</summary>
    public string? Description { get; init; }

    /// <summary>Merges <paramref name="model"/> with <paramref name="defaults"/> and the built-in defaults.</summary>
    /// <param name="model">The model and its own tuning keys.</param>
    /// <param name="defaults">The host's defaults (<see cref="SharplightHostingOptions.Defaults"/>), or null for the built-in ones only.</param>
    /// <returns>The effective settings.</returns>
    /// <exception cref="ArgumentException">The model has no name or no path, an expert read depth or prediction depth out of range, or an image token budget or longest input that is not positive.</exception>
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
        int? concurrent = model.Slots ?? defaults.Slots;
        return new HostedModelSettings
        {
            Name = model.Name,
            Path = model.Path,
            Kind = model.Kind,
            Task = model.Task,
            Device = string.IsNullOrWhiteSpace(device) ? DeviceSpecifications.Auto : device,
            ContextLength = model.ContextLength ?? defaults.ContextLength ?? 4096,
            BatchTokens = model.BatchTokens ?? defaults.BatchTokens ?? 0,
            MaxSequenceLength = Positive(model.MaxSequenceLength ?? defaults.MaxSequenceLength, "maxSequenceLength", model.Name),
            Slots = Math.Max(1, model.Slots ?? defaults.Slots ?? 1),
            ConcurrentRequests = concurrent is { } requests ? Math.Max(1, requests) : null,
            KvCacheTokens = model.KvCacheTokens ?? defaults.KvCacheTokens,
            KvCacheType = model.KvCacheType ?? defaults.KvCacheType,
            Projector = model.Projector ?? defaults.Projector,
            ImageTokens = Positive(model.ImageTokens ?? defaults.ImageTokens, "imageTokens", model.Name),
            DefaultImageTokens = Positive(model.DefaultImageTokens ?? defaults.DefaultImageTokens, "defaultImageTokens", model.Name),
            ChatTemplate = model.ChatTemplate ?? defaults.ChatTemplate,
            ResponseFormatHint = model.ResponseFormatHint ?? defaults.ResponseFormatHint,
            Auxiliary = model.Auxiliary is { } auxiliary ? new Dictionary<string, string>(auxiliary, StringComparer.Ordinal) : new Dictionary<string, string>(),
            Lazy = model.Lazy ?? defaults.Lazy ?? false,
            Pinned = model.Pinned ?? defaults.Pinned ?? false,
            CpuOffload = model.CpuOffload ?? defaults.CpuOffload ?? false,
            Experts = experts,
            DisabledFeatures = model.DisabledFeatures is { } disabled ? [.. disabled] : [],
            MatrixPrecision = model.MatrixPrecision ?? defaults.MatrixPrecision ?? Runtime.MatrixPrecision.Strict,
            BatchInvariant = model.BatchInvariant ?? defaults.BatchInvariant ?? false,
            Performance = HostedPerformanceOptions.Resolve(model.Performance, defaults.Performance),
            PackageGraphs = model.PackageGraphs ?? defaults.PackageGraphs ?? Models.PackageGraphs.Auto,
            AudioFeatureExtraction = model.AudioFeatureExtraction ?? defaults.AudioFeatureExtraction ?? Tasks.AudioFeatureExtraction.Auto,
            WarmUp = model.WarmUp ?? defaults.WarmUp ?? true,
            OwnVoice = model.OwnVoice ?? defaults.OwnVoice ?? true,
            SpokenFirstAudioHold = model.SpokenFirstAudioHold ?? defaults.SpokenFirstAudioHold,
            IdleTimeout = idle > TimeSpan.Zero ? idle : null,
            MaxQueue = model.MaxQueue ?? defaults.MaxQueue ?? 64,
            Description = model.Description ?? model.Path,
        };
    }

    private static int? Positive(int? value, string key, string model)
    {
        return value is <= 0
            ? throw new ArgumentException($"Model '{model}': {key} must be positive (got {value}); leave it unset for the built-in default.", nameof(model))
            : value;
    }
}
