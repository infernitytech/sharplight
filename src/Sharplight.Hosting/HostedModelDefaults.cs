namespace Sharplight.Hosting;

/// <summary>
/// Settings that apply to every model of a host that does not set its own (<see cref="HostedModelOptions"/>). Bound from the
/// <c>defaults</c> object of the hosting JSON file or set in code.
/// </summary>
public sealed class HostedModelDefaults
{
    /// <summary>
    /// Where models run when they name no device: <c>auto</c> (default: the GPU with the most free memory, discrete before integrated, else the CPU), <c>gpu</c>, <c>cpu</c>,
    /// a GPU index (<c>0</c>), a device id (<c>vulkan:1</c>) or several of them separated by commas to split a model over them.
    /// </summary>
    public string Device { get; set; } = DeviceSpecifications.Auto;

    /// <summary>Context length per sequence, in tokens.</summary>
    public int ContextLength { get; set; } = 4096;

    /// <summary>Maximum rows of one forward pass; 0 = chosen from the model's footprint and the free memory (chat models; 512 for the others).</summary>
    public int BatchTokens { get; set; }

    /// <summary>Concurrent sequences of a chat model (batched per forward pass).</summary>
    public int Slots { get; set; } = 4;

    /// <summary>Decode micro-batches of a chat model (scheduler lanes, <see cref="Llm.Serving.Hosting.ChatModelOptions.MicroBatches"/>); default 0, automatic:
    /// one lane per pipeline stage over segment workers while each lane keeps at least 16 slots, else one.</summary>
    public int MicroBatches { get; set; }

    /// <summary>Paged KV cache: one pool of this many tokens shared by the slots; null reserves the full context per slot.</summary>
    public long? KvCacheTokens { get; set; }

    /// <summary>Element type of the KV cache (<c>f16</c>, <c>f32</c>, <c>q8_0</c>, <c>q4_0</c>); null = the model's default.</summary>
    public string? KvCacheType { get; set; }

    /// <summary>Run layers that do not fit on the GPU, and unsupported ops, on the CPU.</summary>
    public bool CpuOffload { get; set; }

    /// <summary>
    /// Opt-in, with <see cref="CpuOffload"/>: routed experts that fit neither the GPU nor host memory stay on disk and are read on demand
    /// (see <c>TaskLoadOptions.ExpertsOnDisk</c>).
    /// </summary>
    public bool ExpertsOnDisk { get; set; }

    /// <summary>
    /// With <see cref="ExpertsOnDisk"/>: reads of experts in flight at most, or null (default) for the reader's own depth, which the expert
    /// store widens on high-latency storage (<see cref="Tasks.TaskLoadOptions.ExpertReadDepth"/>; <c>SHARPLIGHT_EXPERT_READ_DEPTH</c> overrides it).
    /// </summary>
    public int? ExpertReadDepth { get; set; }

    /// <summary>
    /// With <see cref="ExpertsOnDisk"/>: routed layers ahead whose experts are predicted and read ahead: 0 none, 1 (default) the next layer, 2 also
    /// the one after it, for slow drives (<see cref="Tasks.TaskLoadOptions.ExpertPredictionLayers"/>; the toggles <c>SHARPLIGHT_EXPERT_PREDICT</c> /
    /// <c>_AHEAD</c> override it).
    /// </summary>
    public int ExpertPredictionLayers { get; set; } = 1;

    /// <summary>
    /// Precision of the products of f32-weight matmuls, convolutions and attention: <c>strict</c> (default, as accurate as f32), <c>fast</c>
    /// (TF32-class, opt-in) or <c>full</c> (f32-accurate activations for f16 / bf16 weights too); see
    /// <see cref="Tasks.TaskLoadOptions.MatrixPrecision"/>. The toggle <c>SHARPLIGHT_MATRIX_PRECISION</c> overrides it.
    /// </summary>
    public Runtime.MatrixPrecision MatrixPrecision { get; set; }

    /// <summary>
    /// What loading an <c>.slm</c> package does with its stored graphs: <c>auto</c> (default; rebuilt from the package's weights and metadata
    /// when the load options or a newer builder call for it and it can be), <c>stored</c> (always the stored graphs) or <c>rebuild</c> (always
    /// rebuilt; fails when the package cannot be); see <see cref="Models.AdapterOptions.PackageGraphs"/>. Other model files ignore it.
    /// </summary>
    public Models.PackageGraphs PackageGraphs { get; set; }

    /// <summary>Allow faster kernels with reduced (f16) precision where the default keeps near-f32 accuracy.</summary>
    public bool ReducedPrecision { get; set; }

    /// <summary>
    /// The block-scaled FP8 mode for models with block-scaled E4M3 weights on devices that have it (default on; see
    /// <see cref="Tasks.TaskLoadOptions.BlockScaledFp8"/>); false keeps the checkpoints' f32 scales.
    /// </summary>
    public bool BlockScaledFp8 { get; set; } = true;

    /// <summary>Waiting requests per chat model before new ones are refused (HTTP 429).</summary>
    public int MaxQueue { get; set; } = 64;

    /// <summary>Prompt rows per step and sequence, interleaved with decoding; 0 = the step's rows.</summary>
    public int PrefillChunk { get; set; }

    /// <summary>Reuse cached KV of earlier prompts with the same prefix (prefix caching; <see cref="Llm.Serving.EngineOptions.PrefixCache"/>).</summary>
    public bool PrefixCache { get; set; } = true;

    /// <summary>Recurrent-state snapshots for prefix caching of models with recurrent state (null: the default; 0: none).</summary>
    public int? KvStateSnapshots { get; set; }

    /// <summary>Slots whose full windows the window-sized KV pool of a sliding-window model holds at once (null: all slots; <see cref="Llm.Serving.Hosting.ChatModelOptions.KvWindowSlots"/>).</summary>
    public int? KvWindowSlots { get; set; }

    /// <summary>Token budget of one engine step; null = the model's batch size.</summary>
    public int? StepTokens { get; set; }

    /// <summary>
    /// Smallest token budget of the load-adaptive engine step (<see cref="Llm.Serving.EngineOptions.MinBatchTokens"/>); null = the
    /// engine's default, 0 = every step uses the whole budget.
    /// </summary>
    public int? MinStepTokens { get; set; }

    /// <summary>
    /// When the floor of the adaptive step budget (<see cref="MinStepTokens"/>) applies (<see cref="Llm.Serving.EngineOptions.StepFloor"/>:
    /// <c>waves</c>, <c>always</c>, <c>full</c>); null = the engine's default (<c>waves</c>).
    /// </summary>
    public Llm.Serving.StepFloorPolicy? StepFloor { get; set; }

    /// <summary>
    /// Rows per sequence holding a slot that the adaptive step budget allows
    /// (<see cref="Llm.Serving.EngineOptions.BatchTokensPerSequence"/>); null = the engine's default (48).
    /// </summary>
    public int? StepRowsPerSequence { get; set; }

    /// <summary>
    /// Latency-bounded engine steps (<see cref="Llm.Serving.EngineOptions.MaxInterTokenLatency"/>), in milliseconds: while some sequence
    /// decodes, a step carries no more rows than the engine's measured step prices fit into this time, so arriving prompts stall the
    /// running streams less (lower ITL tail) at the cost of their own time to first token; null or 0 = off (the default).
    /// </summary>
    public double? MaxInterTokenLatencyMs { get; set; }

    /// <summary>
    /// Paged KV cache: how requests are admitted when the pool runs short (<see cref="Llm.Serving.EngineOptions.KvAdmission"/>:
    /// <c>queue</c> waits for room, <c>preempt</c> admits and preempts the newest running sequences); null = the engine's default (<c>queue</c>).
    /// </summary>
    public Llm.Serving.KvAdmissionPolicy? KvAdmission { get; set; }

    /// <summary>
    /// Whether prompt-bearing steps may be padded to shape buckets so that recorded steps are reused
    /// (<see cref="Llm.Serving.EngineOptions.StepShapeBuckets"/>; the engine pads only on devices that record step shapes and where the pad
    /// rows cost less than a recording, <see cref="Llm.Serving.EngineOptions.PricedStepShapes"/>); null = the engine's default (on).
    /// </summary>
    public bool? StepShapeBuckets { get; set; }

    /// <summary>Draft length of prompt-lookup speculation; 0 disables it.</summary>
    public int NgramDraftTokens { get; set; }

    /// <summary>Draft length of multi-token-prediction speculation (models with an MTP head); 0 disables it.</summary>
    public int MtpDraftTokens { get; set; }

    /// <summary>Smallest confidence of a draft from a block drafter with a confidence head (DSpark); 0 disables the cutoff.</summary>
    public float DraftMinConfidence { get; set; }

    /// <summary>Speculate only while at most this many sequences decode.</summary>
    public int SpeculationMaxBatch { get; set; } = 16;

    /// <summary>Vision projector file for chat models that have none of their own.</summary>
    public string? Projector { get; set; }

    /// <summary>Jinja chat template file that replaces the models' own.</summary>
    public string? ChatTemplate { get; set; }

    /// <summary>
    /// Chat models: append the JSON instruction of a <c>response_format</c> to the system prompt
    /// (<see cref="Llm.Serving.Chat.ModelServiceOptions.ResponseFormatHint"/>; requests may still choose with <c>response_format_hint</c>); null = on.
    /// </summary>
    public bool? ResponseFormatHint { get; set; }
}
