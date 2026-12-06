using Sharplight.Llm.Serving.Speculative;

namespace Sharplight.Llm.Serving;

/// <summary>
/// Scheduler settings of the continuous-batching engine (<see cref="Hosting.BatchingEngineOptions.Scheduler"/>); its queue length, timeouts and finish
/// callback come from <see cref="Hosting.ChatModelOptions"/>. Moves to Sharplight Server with the engine (open-core split, #1946).
/// </summary>
public sealed class EngineOptions
{
    /// <summary>Maximum number of requests waiting for a slot; further submissions throw <see cref="QueueFullException"/>.</summary>
    internal int MaxQueue { get; set; } = 256;
    /// <summary>
    /// Token budget of one step: rows (decode tokens, draft tokens and prompt chunks summed over all sequences) per forward pass
    /// (0 = the decoder's <see cref="IBatchDecoder.MaxBatchTokens"/>). Decode rows are scheduled first, prompt chunks fill the rest,
    /// so this bounds how much a long prompt can slow down the running streams.
    /// </summary>
    public int MaxBatchTokens { get; set; }
    /// <summary>
    /// Load-adaptive step budget: while few sequences hold a slot, a step carries at most <see cref="BatchTokensPerSequence"/> rows
    /// per such sequence, but never fewer than this (0 turns the adaptive budget off: every step may use the whole
    /// <see cref="MaxBatchTokens"/>). A wave of prompts arriving at a lightly loaded engine is then prefilled in several smaller
    /// steps, so the first prompts finish (and stream their first token) earlier, while under load the steps grow to the full
    /// budget, whose larger GEMMs prefill more rows per second.
    /// </summary>
    public int MinBatchTokens { get; set; } = 768;
    /// <summary>
    /// When the floor of the adaptive step budget (<see cref="MinBatchTokens"/>) applies: <see cref="StepFloorPolicy.Waves"/> (default) only
    /// while no sequence decodes, <see cref="StepFloorPolicy.Always"/> to every step (the earlier default), <see cref="StepFloorPolicy.Full"/>
    /// the whole budget while some sequence decodes. The environment variable <c>SHARPLIGHT_STEP_FLOOR_WAVES</c> (<c>1</c>, <c>0</c>,
    /// <c>full</c>) overrides it for the process.
    /// </summary>
    internal StepFloorPolicy StepFloor { get; set; } = StepFloorPolicy.Waves;
    /// <summary>
    /// Rows per sequence holding a slot that the adaptive step budget allows (see <see cref="MinBatchTokens"/>), rounded up to
    /// <see cref="BatchTokensGranule"/>: while some sequence decodes, a step of 16 slots carries at most 768 rows by default. Larger values
    /// prefill a wave of prompts in fewer, longer steps (fewer decode gaps carry a prompt: lower ITL p95, slightly higher throughput on
    /// MoE models) at the cost of TTFT and the ITL p99 of the prompts admitted first (benchmarks.md §100.1). Default 48. The environment
    /// variable <c>SHARPLIGHT_STEP_ROWS_PER_SEQUENCE</c> overrides it for the process.
    /// </summary>
    internal int BatchTokensPerSequence { get; set; } = 48;
    /// <summary>
    /// The adaptive step budget (see <see cref="MinBatchTokens"/>) is rounded up to a multiple of this many rows (1: no rounding). A
    /// prompt-sized GEMM's time follows the count of its token tiles (128 rows on the CUDA provider's FP8 and f16 GEMMs), so a budget
    /// of 1,824 rows costs what 1,920 would (benchmarks.md §90).
    /// </summary>
    internal int BatchTokensGranule { get; set; } = 128;
    /// <summary>
    /// Prompt rows scheduled around token tiles (<see cref="BatchTokensGranule"/>) on measured prices (default on): a step whose rows would
    /// end a few rows past a tile holds those prompt rows back for a later step's decode rows, and a prompt that the budget cuts a few
    /// rows short of its end takes them in this step, each only when the step costs measured on this engine say it is cheaper (the cost of
    /// another token tile against what the rows add to a decode step; benchmarks.md §101). The environment variable
    /// <c>SHARPLIGHT_STEP_TILE_AWARE=0|1</c> overrides it for the process.
    /// </summary>
    internal bool TileAwarePrompts { get; set; } = true;
    /// <summary>
    /// Latency-bounded steps (<see cref="MaxInterTokenLatency"/>, <see cref="MaxStepStretch"/>) sized on token-tile edges (#1777, default on):
    /// the step price has a term per token tile the prompt rows start (<see cref="BatchTokensGranule"/>; none up to half a tile, the rows of
    /// the decode-sized GEMMs), a bounded step of more than half a tile but less than a tile stops at half a tile, a pace floor inside such
    /// a tile fills it, and a prompt takes its short rest with its last chunk only where the prices say that costs no more than a later
    /// step would. The environment variable <c>SHARPLIGHT_STEP_TILE_EDGES=0|1</c> overrides it for the process.
    /// </summary>
    internal bool TileEdgeSteps { get; set; } = true;
    /// <summary>
    /// Prompt chunk sizes chosen on measured prices while some sequence decodes (default on): when the prompt rows of the steps measured
    /// on this engine cost less per row in smaller chunks (their price over the decode-only step grows with the chunk, as where prompt
    /// rows ride the decode rows' weight reads), the budget is <see cref="SmallChunkRowsPerSequence"/> rows per slot instead of
    /// <see cref="BatchTokensPerSequence"/>; where larger chunks are as cheap or cheaper per row (expert GEMMs that read more experts as
    /// rows grow), it stays <see cref="BatchTokensPerSequence"/>. Needs <see cref="TileAwarePrompts"/> (its step prices). Once the larger
    /// chunks are measured, a few steps of the smaller ones run to measure them too, and the switch back needs a clearer difference than
    /// the switch to them (benchmarks.md §290).
    /// </summary>
    internal bool PricedPromptChunks { get; set; } = true;
    /// <summary>
    /// Rows per sequence holding a slot of a decoding step's budget when <see cref="PricedPromptChunks"/> chooses the smaller chunks
    /// (default 16: 256 rows at 16 slots; at most <see cref="BatchTokensPerSequence"/>).
    /// </summary>
    internal int SmallChunkRowsPerSequence { get; set; } = 16;
    /// <summary>
    /// Steps that carry prompt rows run in shape buckets (default on): their rows are padded up to a multiple of 64 on the last prompt
    /// chunk (positions the sequence has not reached yet), their logits rows up to a multiple of 8 and their run table to the slot count,
    /// so steps with nearby row counts replay one recorded step (a CUDA graph) instead of each paying the first run of a new shape (its
    /// recording, then its capture). Applies to decoders whose caches allow it (paged, causal attention, no recurrent state or
    /// window-sized caches); others run every step at its exact shape (benchmarks.md §114). Only on devices that record their work per
    /// step shape (<see cref="Runtime.ICompiledSegment.RecordsShapes"/>), and with <see cref="PricedStepShapes"/> only where the pad rows
    /// cost less than the recording they may save.
    /// </summary>
    internal bool StepShapeBuckets { get; set; } = true;
    /// <summary>
    /// With <see cref="StepShapeBuckets"/>, pad a step only where its pad rows cost no more than recording a new step shape (default on): the
    /// engine measures both on its own steps (a step's time per row, pad rows included; the recording time the device reports) and runs a
    /// step at its exact shape until both are measured and wherever the pad rows cost more. GPUs whose prompt rows are cheap next to a
    /// recording (CUDA / Vulkan, 64-row GEMM tiles) keep padding; slow devices (tens of prompt tokens per second, where padding 4 new
    /// tokens to 64 rows cost about a second of time to first token, #651) stop. False pads wherever the caches allow, as before #651.
    /// The environment variable <c>SHARPLIGHT_STEP_SHAPE_PRICED</c> (<c>0</c>, <c>1</c>) overrides it for the process.
    /// </summary>
    internal bool PricedStepShapes { get; set; } = true;
    /// <summary>
    /// Latency-bounded steps (null, the default: off): while some sequence decodes, a step carries no more rows than the step prices
    /// measured on this engine predict to run within this time, so prompts that arrive while others stream are prefilled in steps that
    /// keep the streams' inter-token latency near the target instead of riding one long step (benchmarks.md §349). Bounds the budget
    /// that the other step settings give (<see cref="BatchTokensPerSequence"/>, <see cref="StepFloor"/>, <see cref="MaxBatchTokens"/>);
    /// a step always carries its decode rows and a few prompt rows, so set it above the decode-only step time of the expected load.
    /// Steps of an idle engine's prompt wave (no sequence decodes) are not bounded, and neither are the first steps before prices exist.
    /// The price is the time to first token of prompts that arrive while others decode: chat streaming trades it for a bounded ITL tail,
    /// batch throughput keeps it off.
    /// </summary>
    public TimeSpan? MaxInterTokenLatency { get; set; }
    /// <summary>
    /// Relative step bound (#1685): while some sequence decodes, a step carries no more prompt rows than the step prices measured on this
    /// engine predict to keep it within this multiple of the decode-only step of its decode rows, so a prompt that arrives while others
    /// stream enters in chunks beside their decode rows instead of stalling them for one long step (the closed-loop ITL tail). The waiting
    /// prompt rows still enter within a share of a generation (larger steps where many prompts wait). 0 (the default) turns it off; ignored
    /// where <see cref="MaxInterTokenLatency"/> is set (that target replaces it). Off by default: on the RTX PRO 6000 a stretch of 3-4 halves the
    /// closed-loop ITL p99 of Qwen3.8-27B (CUDA) for 0-5 % throughput, but costs Vulkan K-quant models 14-24 % and small models up to 9 %
    /// without lowering their tail (docs/benchmarks/1685.md). The environment variable <c>SHARPLIGHT_STEP_STRETCH</c> overrides it for the process.
    /// </summary>
    public double MaxStepStretch { get; set; }
    /// <summary>
    /// Wave hold (#1763; null, the default: off): while the engine prefills a wave of prompts that arrived at an idle engine (no sequence
    /// decoding), a sequence whose prompt is done emits its first token at once but decodes only when the wave's prompts are all in, so
    /// the wave's streams decode in step as vLLM's do (no later prompt of the wave stalls them: the closed-loop ITL tail). Each request of
    /// such a wave gets one longer gap between its first and second token, at most this long: the hold ends when it has lasted this long,
    /// or when the engine's measured step prices predict that its remaining prompt rows would make it last longer. Prompts that arrive
    /// while others decode are not affected. The environment variable <c>SHARPLIGHT_WAVE_HOLD_MS</c> overrides it for the process
    /// (0 = off).
    /// </summary>
    public TimeSpan? MaxWaveHold { get; set; }
    /// <summary>
    /// Paged KV cache: what happens when the pool runs short of blocks. <see cref="KvAdmissionPolicy.Queue"/> (default) admits a request only
    /// with room for its prompt and some growth, so new requests wait while the pool is full; <see cref="KvAdmissionPolicy.Preempt"/> admits on
    /// the prompt alone and preempts the newest running sequences (recomputing them later) when the running ones need blocks. The
    /// environment variable <c>SHARPLIGHT_KV_ADMISSION</c> (<c>queue</c>, <c>preempt</c>) overrides it for the process.
    /// </summary>
    public KvAdmissionPolicy KvAdmission { get; set; } = KvAdmissionPolicy.Queue;
    /// <summary>
    /// Maximum prompt rows of one sequence per step (0, the default: the step's token budget, so a prompt takes whole passes of the
    /// decoder's rows). Smaller chunks interleave long prefills with other sequences' decoding at the cost of prefill speed.
    /// </summary>
    public int PrefillChunk { get; set; }
    /// <summary>
    /// Prefix caching: reuse the KV blocks (and, for models with recurrent state, state snapshots) of earlier prompts that share a
    /// prefix with a new one, within the same cache namespace (<see cref="GenerationRequestBase.CachePartition"/>, <see cref="GenerationRequestBase.CacheSalt"/>).
    /// </summary>
    public bool PrefixCache { get; set; } = true;
    /// <summary>
    /// Models with recurrent state: least prompt tokens between two state snapshots kept where a prefill chunk ends anyway (the step
    /// budget cut it; such snapshots cost no pass). Within that bound the engine keeps the state at every such chunk end where recomputing
    /// the tokens since the previous snapshot would cost more than copying the state, by its estimate of step costs. Snapshots at prefixes
    /// shared with other prompts and at prompt ends are priced the same way (one more pass for the prompt against the recomputation they
    /// save). 0 (the default): the cost estimate alone decides.
    /// </summary>
    public int StateSnapshotInterval { get; set; }
    /// <summary>
    /// Prepare the decode steps of every batch size when the engine starts (<see cref="IBatchDecoder.PrepareDecodeSteps"/>; e.g. Vulkan
    /// records their command buffers), so the first steps of a load do not wait for it. Costs start-up time (Qwen3.5-0.8B at 64 slots:
    /// see docs/kv-cache.md section 2.6). Default on.
    /// </summary>
    internal bool PrepareDecodeSteps { get; set; } = true;
    /// <summary>
    /// Image and audio prompts (<see cref="GenerationRequest.PromptMedia"/>): bytes of encoder outputs kept by content hash, so a repeated
    /// image whose KV blocks are no longer cached skips the encoder (default 256 MiB; 0 keeps none).
    /// </summary>
    public long MediaCacheBytes { get; set; } = 256L << 20;
    /// <summary>
    /// Image and audio prompts: most embedding rows encoded before one step (at least one content, default 0: the step's token budget). The
    /// encoder runs on the scheduler thread, so every running stream waits for it; a smaller budget spreads a burst of new images over steps.
    /// </summary>
    public int MediaEncodeRowsPerStep { get; set; }
    /// <summary>The step cost estimate the engine starts from and keeps learning (null: defaults); tests pass a frozen one.</summary>
    internal StepCostModel? StepCost { get; set; }
    /// <summary>Applied to requests without their own <see cref="GenerationRequestBase.Timeout"/>.</summary>
    internal TimeSpan? DefaultTimeout { get; set; }
    /// <summary>Applied to requests without their own <see cref="GenerationRequestBase.QueueTimeout"/>.</summary>
    internal TimeSpan? DefaultQueueTimeout { get; set; }
    /// <summary>Half-life of the per-tenant usage that fair queuing compares (see <see cref="GenerationRequestBase.Tenant"/>).</summary>
    internal TimeSpan FairShareHalfLife { get; set; } = TimeSpan.FromSeconds(60);
    /// <summary>
    /// Speculative decoding: proposes draft tokens that the target model verifies in one pass (the engine takes ownership).
    /// Used only when the decoder can roll back the rows of rejected drafts (<see cref="IBatchDecoder.MaxSpeculativeRows"/> above 1:
    /// attention-only models, or models with recurrent state from <see cref="M:Sharplight.Llm.LlmModel.CreateBatchDecoder(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/> with
    /// <c>draftTokens</c>), returns more than one logits row per step (<c>maxLogitsRows</c>) and, for a speculator that reads
    /// hidden states, exposes them; it is disposed and ignored otherwise.
    /// </summary>
    internal ISpeculator? Speculator { get; set; }
    /// <summary>
    /// Speculate only while at most this many sequences decode: large batches are compute bound, where verifying drafts costs
    /// more than it saves.
    /// </summary>
    public int SpeculationMaxBatch { get; set; } = 16;
    /// <summary>
    /// Most draft rows verified per step over all sequences: with many sequences decoding, each gets
    /// <c>SpeculationMaxDraftRows / sequences</c> drafts (at least 1, at most <see cref="ISpeculator.MaxDraftTokens"/>), so the
    /// step grows less as the batch, and with it the compute share of the step, grows.
    /// </summary>
    public int SpeculationMaxDraftRows { get; set; } = 16;
    /// <summary>
    /// Called once per finished request (any reason) with its usage and timings, for statistics and request logs. Runs on the
    /// scheduler thread after the final chunk was written (an engine with several lanes calls it from each lane's thread, possibly at the same
    /// time): keep it short, non-blocking and thread-safe; exceptions are ignored.
    /// </summary>
    internal Action<FinishedRequest>? RequestFinished { get; set; }

    /// <summary>A shallow copy (the options are a bindable class, so callers adjust the copy instead of the shared instance).</summary>
    internal EngineOptions Copy() => (EngineOptions)MemberwiseClone();
}
