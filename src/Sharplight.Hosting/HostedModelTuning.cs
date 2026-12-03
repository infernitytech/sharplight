using System.Text.Json.Serialization;

namespace Sharplight.Hosting;

/// <summary>
/// The tuning keys of a hosted model, one shape for a model's own settings (<see cref="HostedModelOptions"/>, which adds what names the model)
/// and for the host's defaults (<see cref="SharplightHostingOptions.Defaults"/>): every key can be set for one model and as the default of all.
/// Null means unset: a model's unset key takes the default's, an unset default the built-in value named on the key. The resolved, read-only
/// form is <see cref="HostedModelSettings"/>. Bound from the <c>defaults</c> object and the <c>models</c> entries of the hosting JSON / configuration.
/// </summary>
public class HostedModelTuning
{
    /// <summary>
    /// Where the model runs: <c>auto</c> (built-in default: the GPU with the most free memory, discrete before integrated, else the CPU), <c>gpu</c>,
    /// <c>cpu</c>, a GPU index (<c>0</c>), a device id (<c>vulkan:1</c>) or several of them separated by commas to split a model over them.
    /// </summary>
    [JsonConverter(typeof(DeviceSpecificationJsonConverter))]
    public string? Device { get; set; }

    /// <summary>Context length per sequence, in tokens (built-in default 4096).</summary>
    public int? ContextLength { get; set; }

    /// <summary>Maximum rows of one forward pass; 0 (built-in default) = chosen from the model's footprint and the free memory (chat models; 512 for the others).</summary>
    public int? BatchTokens { get; set; }

    /// <summary>
    /// Concurrent sequences of a chat model (batched per forward pass; built-in default 4); the concurrent conversations of a speech-to-speech model
    /// and the concurrent live transcriptions of a speech-recognition model (one client each over the shared weights; built-in default 1).
    /// </summary>
    public int? Slots { get; set; }

    /// <summary>
    /// Decode micro-batches of a chat model (scheduler lanes, <see cref="Llm.Serving.Hosting.ChatModelOptions.MicroBatches"/>); 0 (built-in default):
    /// automatic, one lane per pipeline stage over segment workers while each lane keeps at least 16 slots, else one.
    /// </summary>
    public int? MicroBatches { get; set; }

    /// <summary>Paged KV cache of a chat model: one pool of this many tokens shared by the slots; unset reserves the full context per slot.</summary>
    public long? KvCacheTokens { get; set; }

    /// <summary>Element type of the KV cache (<c>f16</c>, <c>f32</c>, <c>q8_0</c>, <c>f8e4m3_b32</c>, <c>q4_0</c>); unset = the model's default.</summary>
    public string? KvCacheType { get; set; }

    /// <summary>Vision projector file of a chat model that has none of its own.</summary>
    public string? Projector { get; set; }

    /// <summary>Jinja chat template file that replaces the model's own (chat models).</summary>
    public string? ChatTemplate { get; set; }

    /// <summary>
    /// Chat models: append the JSON instruction of a <c>response_format</c> to the system prompt
    /// (<see cref="Llm.Serving.Chat.ModelServiceOptions.ResponseFormatHint"/>; requests may still choose with <c>response_format_hint</c>); built-in default on.
    /// </summary>
    public bool? ResponseFormatHint { get; set; }

    /// <summary>Load on the first request instead of when the host starts (built-in default: at startup). On-demand models are always lazy.</summary>
    public bool? Lazy { get; set; }

    /// <summary>Never evict the model for memory and never unload it when idle (built-in default off).</summary>
    public bool? Pinned { get; set; }

    /// <summary>Run layers that do not fit on the GPU, and unsupported ops, on the CPU (built-in default off).</summary>
    public bool? CpuOffload { get; set; }

    /// <summary>
    /// Opt-in, with <see cref="CpuOffload"/>: routed experts that fit neither the GPU nor host memory stay on disk and are read on demand (MoE models
    /// larger than RAM + VRAM, decode at the disk's speed; see <see cref="Tasks.TaskLoadOptions.ExpertsOnDisk"/>).
    /// </summary>
    public bool? ExpertsOnDisk { get; set; }

    /// <summary>
    /// With <see cref="ExpertsOnDisk"/>: bytes of host memory for the cache of experts read from disk (JSON: a number of bytes or <c>"4G"</c>);
    /// unset = sized from the free host memory.
    /// </summary>
    [JsonPropertyName("expertCache")]
    [JsonConverter(typeof(NullableMemorySizeJsonConverter))]
    public long? ExpertCacheBytes { get; set; }

    /// <summary>
    /// With <see cref="ExpertsOnDisk"/>: reads of experts in flight at most (at least 1), unset for the reader's own depth, which the expert store
    /// widens on high-latency storage (<see cref="Tasks.TaskLoadOptions.ExpertReadDepth"/>; <c>SHARPLIGHT_EXPERT_READ_DEPTH</c> overrides it).
    /// </summary>
    public int? ExpertReadDepth { get; set; }

    /// <summary>
    /// With <see cref="ExpertsOnDisk"/>: routed layers ahead whose experts are predicted and read ahead: 0 none, 1 (built-in default) the next layer,
    /// 2 also the one after it, for slow drives (<see cref="Tasks.TaskLoadOptions.ExpertPredictionLayers"/>; the toggles <c>SHARPLIGHT_EXPERT_PREDICT</c> /
    /// <c>_AHEAD</c> override it).
    /// </summary>
    public int? ExpertPredictionLayers { get; set; }

    /// <summary>
    /// Precision of the products of f32-weight matmuls, convolutions and attention: <c>strict</c> (built-in default, as accurate as f32), <c>fast</c>
    /// (TF32-class, opt-in) or <c>full</c> (f32-accurate activations for f16 / bf16 weights too); see <see cref="Tasks.TaskLoadOptions.MatrixPrecision"/>.
    /// The toggle <c>SHARPLIGHT_MATRIX_PRECISION</c> overrides it.
    /// </summary>
    public Runtime.MatrixPrecision? MatrixPrecision { get; set; }

    /// <summary>
    /// What loading an <c>.slm</c> package does with its stored graphs: <c>auto</c> (built-in default; rebuilt from the package's weights and metadata
    /// when the load options or a newer builder call for it and it can be), <c>stored</c> (always the stored graphs) or <c>rebuild</c> (always rebuilt;
    /// fails when the package cannot be); see <see cref="Models.AdapterOptions.PackageGraphs"/>. Other model files ignore it.
    /// </summary>
    public Models.PackageGraphs? PackageGraphs { get; set; }

    /// <summary>Allow faster kernels with reduced (f16) precision where the default keeps near-f32 accuracy (built-in default off).</summary>
    public bool? ReducedPrecision { get; set; }

    /// <summary>
    /// The block-scaled FP8 mode for models with block-scaled E4M3 weights on devices that have it (built-in default on; see
    /// <see cref="Tasks.TaskLoadOptions.BlockScaledFp8"/>); false keeps the checkpoints' f32 scales.
    /// </summary>
    public bool? BlockScaledFp8 { get; set; }

    /// <summary>
    /// Unload the model after it served nothing for this long (it reloads on demand); zero = never, as is unset (the built-in default). JSON: a number
    /// of seconds, or a span such as <c>"90s"</c>, <c>"10m"</c>, <c>"1h"</c> or <c>"00:10:00"</c>.
    /// </summary>
    [JsonConverter(typeof(NullableSecondsTimeSpanJsonConverter))]
    public TimeSpan? IdleTimeout { get; set; }

    /// <summary>Waiting requests per chat model before new ones are refused (HTTP 429; built-in default 64).</summary>
    public int? MaxQueue { get; set; }

    /// <summary>Prompt rows per step and sequence, interleaved with decoding; 0 (built-in default) = the step's rows.</summary>
    public int? PrefillChunk { get; set; }

    /// <summary>Reuse cached KV of earlier prompts with the same prefix (prefix caching, built-in default on; <see cref="Llm.Serving.EngineOptions.PrefixCache"/>).</summary>
    public bool? PrefixCache { get; set; }

    /// <summary>Recurrent-state snapshots for prefix caching of models with recurrent state (unset: the engine's default; 0: none).</summary>
    public int? KvStateSnapshots { get; set; }

    /// <summary>Slots whose full windows the window-sized KV pool of a sliding-window model holds at once (unset: all slots; <see cref="Llm.Serving.Hosting.ChatModelOptions.KvWindowSlots"/>).</summary>
    public int? KvWindowSlots { get; set; }

    /// <summary>Token budget of one engine step; unset = the model's batch size.</summary>
    public int? StepTokens { get; set; }

    /// <summary>
    /// Smallest token budget of the load-adaptive engine step (<see cref="Llm.Serving.EngineOptions.MinBatchTokens"/>); unset = the engine's default,
    /// 0 = every step uses the whole budget.
    /// </summary>
    public int? MinStepTokens { get; set; }

    /// <summary>
    /// When the floor of the adaptive step budget (<see cref="MinStepTokens"/>) applies (<see cref="Llm.Serving.EngineOptions.StepFloor"/>:
    /// <c>waves</c>, <c>always</c>, <c>full</c>); unset = the engine's default (<c>waves</c>).
    /// </summary>
    public Llm.Serving.StepFloorPolicy? StepFloor { get; set; }

    /// <summary>
    /// Rows per sequence holding a slot that the adaptive step budget allows (<see cref="Llm.Serving.EngineOptions.BatchTokensPerSequence"/>); unset =
    /// the engine's default (48).
    /// </summary>
    public int? StepRowsPerSequence { get; set; }

    /// <summary>
    /// Paged KV cache: how requests are admitted when the pool runs short (<see cref="Llm.Serving.EngineOptions.KvAdmission"/>: <c>queue</c> waits for
    /// room, <c>preempt</c> admits and preempts the newest running sequences); unset = the engine's default (<c>queue</c>).
    /// </summary>
    public Llm.Serving.KvAdmissionPolicy? KvAdmission { get; set; }

    /// <summary>
    /// Whether prompt-bearing steps may be padded to shape buckets so that recorded steps are reused (<see cref="Llm.Serving.EngineOptions.StepShapeBuckets"/>;
    /// the engine pads only on devices that record step shapes and where the pad rows cost less than a recording,
    /// <see cref="Llm.Serving.EngineOptions.PricedStepShapes"/>); unset = the engine's default (on).
    /// </summary>
    public bool? StepShapeBuckets { get; set; }

    /// <summary>Draft length of prompt-lookup speculation; 0 (built-in default) disables it.</summary>
    public int? NgramDraftTokens { get; set; }

    /// <summary>Draft length of multi-token-prediction speculation (models with an MTP head); 0 (built-in default) disables it.</summary>
    public int? MtpDraftTokens { get; set; }

    /// <summary>Smallest confidence of a draft from a block drafter with a confidence head (DSpark); 0 (built-in default) disables the cutoff.</summary>
    public float? DraftMinConfidence { get; set; }

    /// <summary>Speculate only while at most this many sequences decode (built-in default 16).</summary>
    public int? SpeculationMaxBatch { get; set; }
}
