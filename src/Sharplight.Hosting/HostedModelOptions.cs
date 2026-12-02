using System.Text.Json.Serialization;
using Sharplight.Llm.Serving.Hosting;

namespace Sharplight.Hosting;

/// <summary>
/// One model of a host and its overrides; every nullable setting falls back to <see cref="ModelHostingOptions.Defaults"/>. Bound from a
/// <c>models</c> entry of the hosting JSON file or created in code (<see cref="IModelHostManager.Register"/>).
/// </summary>
public sealed class HostedModelOptions
{
    /// <summary>The name clients request (unique per host).</summary>
    public string Name { get; set; } = "";

    /// <summary>Model file or directory (<c>.slm</c>, <c>.gguf</c>, a Hugging Face checkpoint, ...).</summary>
    public string Path { get; set; } = "";

    /// <summary>What the model does; selects the loader (<see cref="Loaders.IHostedModelLoaderFactory"/>).</summary>
    [JsonConverter(typeof(JsonStringEnumConverter<ModelKind>))]
    public ModelKind Kind { get; set; } = ModelKind.Chat;

    /// <summary>
    /// For <see cref="ModelKind.Task"/> models: the task kind (<c>speech-recognition</c>, <c>speech-synthesis</c>, <c>image-generation</c>,
    /// ... as in <c>Sharplight.Models.ModelKinds</c>). Optional for <see cref="ModelKind.Embedding"/> models (<c>text-embedding</c>,
    /// <c>multi-vector-embedding</c>, <c>sparse-embedding</c>; default: what the model is) and <see cref="ModelKind.Reranker"/> models
    /// (<c>text-reranking</c>, or <c>multi-vector-embedding</c> for a ColBERT model ranking by MaxSim; default: <c>text-reranking</c>, which
    /// also takes ColBERT models).
    /// </summary>
    public string? Task { get; set; }

    /// <summary>Where the model runs (see <see cref="HostedModelDefaults.Device"/>); null = the default.</summary>
    [JsonConverter(typeof(DeviceSpecificationJsonConverter))]
    public string? Device { get; set; }

    /// <summary>Context length per sequence.</summary>
    public int? ContextLength { get; set; }

    /// <summary>Maximum rows of one forward pass.</summary>
    public int? BatchTokens { get; set; }

    /// <summary>
    /// Concurrent sequences (chat models); concurrent conversations of a speech-to-speech model and concurrent live transcriptions of a speech-recognition model
    /// (one client each over the shared weights, default 1).
    /// </summary>
    public int? Slots { get; set; }

    /// <summary>Paged KV cache size in tokens (chat models).</summary>
    public long? KvCacheTokens { get; set; }

    /// <summary>Element type of the KV cache.</summary>
    public string? KvCacheType { get; set; }

    /// <summary>Vision projector file (chat models).</summary>
    public string? Projector { get; set; }

    /// <summary>Jinja chat template file that replaces the model's own (chat models).</summary>
    public string? ChatTemplate { get; set; }

    /// <summary>
    /// Chat models: append the JSON instruction of a <c>response_format</c> to the system prompt
    /// (<see cref="Llm.Serving.Chat.ModelServiceOptions.ResponseFormatHint"/>; requests may still choose with <c>response_format_hint</c>); null = <see cref="ModelHostingOptions.Defaults"/>.
    /// </summary>
    public bool? ResponseFormatHint { get; set; }

    /// <summary>Further files by role (e.g. a vocoder or a VAE of a task model).</summary>
    public Dictionary<string, string>? Auxiliary { get; set; }

    /// <summary>Load on the first request instead of at startup; null = <see cref="ModelHostingOptions.Lazy"/>.</summary>
    public bool? Lazy { get; set; }

    /// <summary>Never evict the model for memory and never unload it when idle.</summary>
    public bool? Pinned { get; set; }

    /// <summary>Run layers that do not fit on the GPU on the CPU.</summary>
    public bool? CpuOffload { get; set; }

    /// <summary>
    /// With CPU offload: leave routed experts that fit neither the GPU nor host memory on disk and read them on demand (MoE models larger
    /// than RAM + VRAM, decode at the disk's speed); null = <see cref="HostedModelDefaults.ExpertsOnDisk"/>.
    /// </summary>
    public bool? ExpertsOnDisk { get; set; }

    /// <summary>
    /// The block-scaled FP8 mode for this model (see <see cref="Tasks.TaskLoadOptions.BlockScaledFp8"/>); null =
    /// <see cref="HostedModelDefaults.BlockScaledFp8"/>.
    /// </summary>
    public bool? BlockScaledFp8 { get; set; }

    /// <summary>With <see cref="ExpertsOnDisk"/>: GiB of host memory for the cache of experts read from disk; null = sized from the free host memory.</summary>
    public double? ExpertCacheGiB { get; set; }

    /// <summary>
    /// With <see cref="ExpertsOnDisk"/>: reads of experts in flight at most (<see cref="Tasks.TaskLoadOptions.ExpertReadDepth"/>); null =
    /// <see cref="HostedModelDefaults.ExpertReadDepth"/>.
    /// </summary>
    public int? ExpertReadDepth { get; set; }

    /// <summary>
    /// With <see cref="ExpertsOnDisk"/>: routed layers ahead whose experts are predicted and read ahead, 0, 1 or 2
    /// (<see cref="Tasks.TaskLoadOptions.ExpertPredictionLayers"/>); null = <see cref="HostedModelDefaults.ExpertPredictionLayers"/>.
    /// </summary>
    public int? ExpertPredictionLayers { get; set; }

    /// <summary>
    /// Precision of the products of f32-weight matmuls, convolutions and attention (<c>strict</c>, <c>fast</c>, <c>full</c>;
    /// <see cref="Tasks.TaskLoadOptions.MatrixPrecision"/>); null = <see cref="HostedModelDefaults.MatrixPrecision"/>.
    /// </summary>
    public Runtime.MatrixPrecision? MatrixPrecision { get; set; }

    /// <summary>
    /// What loading an <c>.slm</c> package does with its stored graphs (<c>auto</c>, <c>stored</c>, <c>rebuild</c>;
    /// <see cref="Models.AdapterOptions.PackageGraphs"/>); null = <see cref="HostedModelDefaults.PackageGraphs"/>.
    /// </summary>
    public Models.PackageGraphs? PackageGraphs { get; set; }

    /// <summary>Unload after this many idle seconds (zero or less: never); null = the host's timeout.</summary>
    public double? IdleTimeoutSeconds { get; set; }

    /// <summary>
    /// Segment workers on other machines (<c>host:port</c>, in pipeline order) that run the later layers of a model too large for this one
    /// (multi-node pipeline parallel, docs/multinode.md): the model is split over <see cref="Device"/> and the workers by free memory. Every
    /// worker serves its own copy of the same model. Null or empty: the model runs on this machine only.
    /// </summary>
    public IList<string>? Workers { get; set; }

    /// <summary>
    /// Chat models: decode micro-batches, scheduler lanes that each step their share of the slots as soon as their previous step returned, so
    /// over <see cref="Workers"/> the pipeline stages work on several batches at once (<see cref="Llm.Serving.Hosting.ChatModelOptions.MicroBatches"/>).
    /// Null: <see cref="HostedModelDefaults.MicroBatches"/>.
    /// </summary>
    public int? MicroBatches { get; set; }

    /// <summary>Free text shown in listings (default: the path).</summary>
    public string? Description { get; set; }
}
