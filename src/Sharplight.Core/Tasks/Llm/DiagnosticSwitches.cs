using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Llm;

/// <summary>
/// Every <c>SHARPLIGHT_*</c> feature toggle (<see cref="Sharplight.Runtime.FeatureToggles"/>: options objects or environment variables) read by the Llm project, read once per process. The defaults are the shipped behavior.
/// <list type="bullet">
/// <item><c>SHARPLIGHT_DEVICE_SAMPLING=0</c>: never sample tokens on the accelerator; logits are downloaded and sampled on the CPU
/// (same as <see cref="LlmLoadOptions.DeviceSampling"/> = false).</item>
/// <item><c>SHARPLIGHT_RECURRENT_STATE=f32|bf16|f16</c>: element type of 16-bit-capable recurrent states, overriding
/// <see cref="Tasks.TaskLoadOptions.RecurrentStateType"/> and the bf16 default of <see cref="Runtime.MatrixPrecision.Reduced"/>
/// (e.g. f32 isolates the other reduced-precision paths, bf16 without reduced precision isolates the state).</item>
/// <item><c>SHARPLIGHT_SCHED_TRACE=1</c>: the serving scheduler writes one line per step to stderr (duration, rows, decode rows, prompt
/// chunks with the reason they end, prefix-cache attaches and state snapshots).</item>
/// <item><c>SHARPLIGHT_STEP_PROFILE=&lt;file&gt;</c>: the serving scheduler writes one CSV line per step to the file (rows, scheduler phases,
/// device time; see <see cref="Serving.StepProfiler"/>).</item>
/// <item><c>SHARPLIGHT_ASYNC_EMIT=0</c>: the serving scheduler decodes and streams each step's tokens before it schedules the next step,
/// also when the decoder runs steps asynchronously (by default that work overlaps the next step on the device).</item>
/// <item><c>SHARPLIGHT_STEP_SNAPSHOTS=0</c>: recurrent-state snapshots for prefix caching are only copied after a step, so a snapshot
/// inside a prompt chunk cuts the chunk (<see cref="Serving.IBatchDecoder.SnapshotsInsideSteps"/> is false; for A/B measurements).</item>
/// <item><c>SHARPLIGHT_DEVICE_RESERVE_MIB=&lt;n&gt;</c>: device memory kept free on every device by a placement that
/// <see cref="Tasks.TaskLoadOptions.DeviceReserveBytes"/> leaves at its default (for measurements).</item>
/// <item><c>SHARPLIGHT_STEP_TILE_AWARE=0|1</c>: prompt rows scheduled around token tiles on measured prices, overriding
/// <see cref="Serving.EngineOptions.TileAwarePrompts"/>.</item>
/// <item><c>SHARPLIGHT_STEP_SHAPE_BUCKETS=0|1</c>: prompt-bearing steps padded to shape buckets (default on), overriding
/// <see cref="Serving.EngineOptions.StepShapeBuckets"/> (the hosting key <c>stepShapeBuckets</c> before #1093).</item>
/// <item><c>SHARPLIGHT_STEP_SHAPE_PRICED=0|1</c>: overrides <see cref="Serving.EngineOptions.PricedStepShapes"/> (A/B of #651's padding price).</item>
/// <item><c>SHARPLIGHT_STEP_FLOOR_WAVES=1|0|full</c>: the serving scheduler's step-floor policy, overriding
/// <see cref="Serving.EngineOptions.StepFloor"/> (waves, always, full).</item>
/// <item><c>SHARPLIGHT_STEP_STRETCH=x</c>: overrides <see cref="Serving.EngineOptions.MaxStepStretch"/> (0 = off; #1685 A/B).</item>
/// <item><c>SHARPLIGHT_WAVE_HOLD_MS=ms</c>: overrides <see cref="Serving.EngineOptions.MaxWaveHold"/> (0 = off; #1763 A/B).</item>
/// <item><c>SHARPLIGHT_STEP_PACE_DIVISOR=n</c>: the latency-bounded steps' prompt pace, waiting prompt rows within 1 / n of a generation
/// (default 16; #1685 A/B).</item>
/// <item><c>SHARPLIGHT_STEP_TILE_EDGES=0|1</c>: latency-bounded steps sized on token-tile edges, overriding
/// <see cref="Serving.EngineOptions.TileEdgeSteps"/> (#1777 A/B).</item>
/// <item><c>SHARPLIGHT_KV_ADMISSION=queue|preempt</c>: how the serving scheduler admits requests when the paged KV cache runs short,
/// overriding <see cref="Serving.EngineOptions.KvAdmission"/>.</item>
/// <item><c>SHARPLIGHT_FP8_BLOCK_SCALED=1|0</c>: the block-scaled FP8 mode on (where the device has it) or off for every load of the
/// process, overriding <see cref="Tasks.TaskLoadOptions.DisabledFeatures"/> for <see cref="DeviceFeatures.BlockScaledFp8"/>.</item>
/// <item><c>SHARPLIGHT_PRUNE_ROWS=0</c>: token decode graphs compute every row in all layers, also in the last layers that write no state
/// (Gemma 4's KV-shared layers; by default they compute only the output rows, #1317). Read whenever a model's graphs are built.</item>
/// <item><c>SHARPLIGHT_MOSHI_WINDOWED_CODEC=1</c>: Moshi conversations encode and decode with the windowed Mimi graphs (up to 128 frames of encoder context per
/// chunk) instead of the streaming ones (#955), for A/B measurements. Read when a conversation starts.</item>
/// <item><c>SHARPLIGHT_SPEECH_TIMING=1</c>: encoder-decoder speech recognizers (Whisper and its derivatives) write one report per request to
/// stderr: wall and device time of the features, the encoder, the decoder's first pass per window, its single-token steps and other passes,
/// and with <c>SHARPLIGHT_MTL_PROFILE=1</c> / <c>SHARPLIGHT_VK_PROFILE=1</c> the encoder's and decoder's GPU time per launch kind
/// (<see cref="Speech.SpeechStageTiming"/>, #1260). Reading device times waits for each run. Read when a recognizer compiles its graphs.</item>
/// <item><c>SHARPLIGHT_SPOKEN_FIRST_AUDIO_HOLD_MS=&lt;n&gt;</c> (#1424, default 1000): the longest the serving scheduler skips its steps while every running request
/// is an answer whose voice works on its first audio (<see cref="Serving.IHiddenStateSink.HoldsGeneration"/>); 0 never holds. Read when an answer is created.</item>
/// <item><c>SHARPLIGHT_SPOKEN_FIRST_AUDIO_SHARE=&lt;0..0.9&gt;</c> (#1495, default 0.7): the share of the device a holding request gets while other requests run
/// beside it: after each step the serving scheduler waits <c>share / (1 - share)</c> of the step's time while some running request holds; 0 steps back to back.
/// Read when an engine is created.</item>
/// <item><c>SHARPLIGHT_T2W_TIMING=1</c> (#1566): MiniCPM-o's token2wav writes one line per decoded chunk to stderr: per graph (encoder, flow estimator passes,
/// HiFT's F0 graph and vocoder) runs, wall, device and wait time, and the host time outside the runs. Diagnostics only. Read once per process.</item>
/// <item><c>SHARPLIGHT_T2W_DEVICE_FLOW=0</c> (#1575): MiniCPM-o's token2wav keeps every streamed answer's flow caches on the host (13 graph runs per chunk)
/// instead of giving one stream at a time device-resident caches and the whole flow as one graph run. A/B measurements only. Read once per process.</item>
/// <item><c>SHARPLIGHT_T2W_RESIDENT_VOICE=0</c> (#1583): MiniCPM-o's token2wav device caches keep no resident copy of the last loaded voice's prompt cache,
/// so every stream reads and uploads it (~200 MB for openbmb's voice) instead of a device copy when the voice is the resident one; saves the copy's device
/// memory (~190 MB). Read once per process.</item>
/// <item><c>SHARPLIGHT_GLINER_HEAD_GROUPS=N</c> (#1859): span (or word) groups of 32 rows a GLiNER extraction pass holds, instead of the default
/// (one full window, or 64 short windows within 128 MB of the head's widest activation); at least one full window. Measurements only. Read at each
/// entity extractor's load.</item>
/// <item><c>SHARPLIGHT_TASK_WARMUP=0|1</c>: overrides <see cref="Tasks.TaskLoadOptions.WarmUp"/> (whether hosts prepare a load's task clients: compile
/// their graphs and run a short silent request, #1463). Read when a host creates the clients of a load.</item>
/// <item><c>SHARPLIGHT_FOLDING_DEVICE_TRUNK=0</c> (#1870): ESMFold's folding trunk runs on the host (<c>Bio.FoldingTrunkBlock</c>) also when the model is on a
/// GPU, instead of the trunk graph on the model's devices (<c>Bio.DeviceFoldingTrunk</c>); <c>1</c> takes the graph on any device, also the CPU. A/B
/// measurements only. Read when a structure predictor is created.</item>
/// </list>
/// </summary>
internal static class DiagnosticSwitches
{
    /// <summary>
    /// False when the decode graphs must not prune rows in layers that write no state (<c>SHARPLIGHT_PRUNE_ROWS=0</c>, #1317); peeked at every graph
    /// build, not recorded as read, so tests can build a reference without pruning (<see cref="FeatureToggles.Set"/>) next to pruned models.
    /// </summary>
    public static bool PruneRows => FeatureToggles.ParseBool(FeatureToggles.Peek("SHARPLIGHT_PRUNE_ROWS")) is not false;

    /// <summary>
    /// True when Moshi conversations (#955), Kyutai STT live transcriptions and Kyutai TTS decodes (#1429) use the windowed Mimi graphs instead of the streaming ones
    /// (<c>SHARPLIGHT_MOSHI_WINDOWED_CODEC=1</c>); peeked when a conversation or live transcription starts and at every TTS decode, so a test can measure both in one process
    /// (<see cref="FeatureToggles.Set"/>).
    /// </summary>
    public static bool MoshiWindowedCodec => FeatureToggles.ParseBool(FeatureToggles.Peek("SHARPLIGHT_MOSHI_WINDOWED_CODEC")) is true;

    /// <summary>The device reserve forced for the process in bytes, or null (<c>SHARPLIGHT_DEVICE_RESERVE_MIB</c>).</summary>
    public static long? DeviceReserve { get; } = FeatureToggles.ReadLong("SHARPLIGHT_DEVICE_RESERVE_MIB") is { } mib && mib >= 0 ? mib << 20 : null;

    /// <summary>False when device sampling is disabled for the process.</summary>
    public static bool DeviceSampling { get; } = FeatureToggles.ReadBool("SHARPLIGHT_DEVICE_SAMPLING") is not false;

    /// <summary>The longest hold for a spoken answer's first audio in ms (<c>SHARPLIGHT_SPOKEN_FIRST_AUDIO_HOLD_MS</c>, default 1000; 0 = none).</summary>
    public static int SpokenFirstAudioHoldMs => Math.Max(0, FeatureToggles.ReadInt("SHARPLIGHT_SPOKEN_FIRST_AUDIO_HOLD_MS") ?? 1000);

    /// <summary>The share of the device a holding request gets beside other running requests (<c>SHARPLIGHT_SPOKEN_FIRST_AUDIO_SHARE</c>, default 0.7, 0-0.9).</summary>
    public static double SpokenFirstAudioShare => FeatureToggles.ReadDouble("SHARPLIGHT_SPOKEN_FIRST_AUDIO_SHARE") is { } share && double.IsFinite(share) ? Math.Clamp(share, 0, 0.9) : 0.7;

    /// <summary>True when the serving scheduler traces its steps.</summary>
    public static bool SchedulerTrace { get; } = FeatureToggles.ReadBool("SHARPLIGHT_SCHED_TRACE") is true;

    /// <summary>False when token emission must not overlap the next step (<c>SHARPLIGHT_ASYNC_EMIT=0</c>).</summary>
    public static bool DeferEmits { get; } = FeatureToggles.ReadBool("SHARPLIGHT_ASYNC_EMIT") is not false;

    /// <summary>
    /// The <see cref="Serving.EngineOptions.BatchTokensPerSequence"/> forced for the process (<c>SHARPLIGHT_STEP_ROWS_PER_SEQUENCE=n</c>, for
    /// A/B measurements), or null.
    /// </summary>
    public static int? BatchTokensPerSequence { get; } = FeatureToggles.ReadInt("SHARPLIGHT_STEP_ROWS_PER_SEQUENCE") is { } rows && rows > 0 ? rows : null;

    /// <summary>
    /// The <see cref="Serving.EngineOptions.MaxStepStretch"/> forced for the process (<c>SHARPLIGHT_STEP_STRETCH=x</c>, 0 = off; for A/B
    /// measurements), or null.
    /// </summary>
    public static double? StepStretch { get; } = FeatureToggles.ReadDouble("SHARPLIGHT_STEP_STRETCH") is { } x && x >= 0 ? x : null;

    /// <summary>
    /// The <see cref="Serving.EngineOptions.MaxWaveHold"/> forced for the process (<c>SHARPLIGHT_WAVE_HOLD_MS=ms</c>, 0 = off; for A/B
    /// measurements), or null.
    /// </summary>
    public static TimeSpan? WaveHold { get; } = FeatureToggles.ReadDouble("SHARPLIGHT_WAVE_HOLD_MS") is { } ms && ms >= 0 ? TimeSpan.FromMilliseconds(ms) : null;

    /// <summary>
    /// The prompt-pace divisor of the latency-bounded steps forced for the process (<c>SHARPLIGHT_STEP_PACE_DIVISOR=n</c>: waiting prompt rows
    /// enter within 1 / n of a generation; default 16; for A/B measurements), or null.
    /// </summary>
    public static int? StepPaceDivisor { get; } = FeatureToggles.ReadInt("SHARPLIGHT_STEP_PACE_DIVISOR") is { } n && n > 0 ? n : null;

    /// <summary>
    /// The <see cref="Serving.EngineOptions.TileEdgeSteps"/> forced for the process (<c>SHARPLIGHT_STEP_TILE_EDGES=0|1</c>, for A/B
    /// measurements), or null.
    /// </summary>
    public static bool? TileEdgeSteps { get; } = FeatureToggles.ReadBool("SHARPLIGHT_STEP_TILE_EDGES");

    /// <summary>
    /// The <see cref="Serving.EngineOptions.TileAwarePrompts"/> forced for the process (<c>SHARPLIGHT_STEP_TILE_AWARE=0|1</c>, for A/B
    /// measurements), or null.
    /// </summary>
    public static bool? TileAwarePrompts { get; } = FeatureToggles.ReadBool("SHARPLIGHT_STEP_TILE_AWARE");

    /// <summary>
    /// The <see cref="Serving.EngineOptions.PricedStepShapes"/> forced for the process (<c>SHARPLIGHT_STEP_SHAPE_PRICED=0|1</c>, for A/B
    /// measurements), or null.
    /// </summary>
    public static bool? PricedStepShapes { get; } = FeatureToggles.ReadBool("SHARPLIGHT_STEP_SHAPE_PRICED");

    /// <summary>
    /// The <see cref="Serving.EngineOptions.StepShapeBuckets"/> forced for the process (<c>SHARPLIGHT_STEP_SHAPE_BUCKETS=0|1</c>), or null.
    /// </summary>
    public static bool? StepShapeBuckets { get; } = FeatureToggles.ReadBool("SHARPLIGHT_STEP_SHAPE_BUCKETS");

    /// <summary>
    /// The step-floor policy forced for the process (<c>SHARPLIGHT_STEP_FLOOR_WAVES</c>, benchmarks.md section 93.4), overriding
    /// <see cref="Serving.EngineOptions.StepFloor"/>: <c>1</c> <see cref="Serving.StepFloorPolicy.Waves"/>, <c>0</c>
    /// <see cref="Serving.StepFloorPolicy.Always"/>, <c>full</c> <see cref="Serving.StepFloorPolicy.Full"/>. Null: the engine options decide.
    /// </summary>
    public static Serving.StepFloorPolicy? StepFloor { get; } = FeatureToggles.Read("SHARPLIGHT_STEP_FLOOR_WAVES") switch
    {
        "1" => Serving.StepFloorPolicy.Waves,
        "0" => Serving.StepFloorPolicy.Always,
        "full" => Serving.StepFloorPolicy.Full,
        _ => null,
    };

    /// <summary>
    /// The KV admission policy forced for the process (<c>SHARPLIGHT_KV_ADMISSION=queue|preempt</c>), overriding
    /// <see cref="Serving.EngineOptions.KvAdmission"/>. Null: the engine options decide.
    /// </summary>
    public static Serving.KvAdmissionPolicy? KvAdmission { get; } = FeatureToggles.Read("SHARPLIGHT_KV_ADMISSION")?.ToLowerInvariant() switch
    {
        "queue" => Serving.KvAdmissionPolicy.Queue,
        "preempt" => Serving.KvAdmissionPolicy.Preempt,
        _ => null,
    };

    /// <summary>
    /// The block-scaled FP8 mode forced for the process (<c>SHARPLIGHT_FP8_BLOCK_SCALED=1|0</c>), overriding
    /// <see cref="DeviceFeatures.BlockScaledFp8"/> in <see cref="Tasks.TaskLoadOptions.DisabledFeatures"/>; null: the load options decide.
    /// </summary>
    public static bool? Fp8BlockScaled { get; } = FeatureToggles.ReadBool("SHARPLIGHT_FP8_BLOCK_SCALED");

    /// <summary>
    /// False when block drafters (DFlash / DSpark) feed context rows through their draft graph instead of the context pass
    /// (<c>SHARPLIGHT_DRAFT_CONTEXT=0</c>, <see cref="Models.WellKnown.DraftContextGraph"/>; for A/B checks).
    /// </summary>
    public static bool DraftContextPass { get; } = FeatureToggles.ReadBool("SHARPLIGHT_DRAFT_CONTEXT") is not false;

    /// <summary>
    /// False when a block drafter's context pass reads the target's hidden taps back to the host and uploads them
    /// (<c>SHARPLIGHT_DRAFT_DEVICE_FEATURES=0</c>) instead of copying them on the device where both models share one (#950; for A/B checks).
    /// </summary>
    public static bool DraftDeviceFeatures { get; } = FeatureToggles.ReadBool("SHARPLIGHT_DRAFT_DEVICE_FEATURES") is not false;

    /// <summary>The file of the serving step profile, or null.</summary>
    public static string? StepProfile { get; } = FeatureToggles.Read("SHARPLIGHT_STEP_PROFILE");

    /// <summary>False when steps must not keep recurrent state inside an input (<c>SHARPLIGHT_STEP_SNAPSHOTS=0</c>).</summary>
    public static bool StepSnapshots { get; } = FeatureToggles.ReadBool("SHARPLIGHT_STEP_SNAPSHOTS") is not false;

    /// <summary>The recurrent state type forced for the process, or null.</summary>
    public static DataType? RecurrentState { get; } = FeatureToggles.Read("SHARPLIGHT_RECURRENT_STATE")?.ToLowerInvariant() switch
    {
        null or "" => null,
        "f32" => DataType.F32,
        "bf16" => DataType.BF16,
        "f16" => DataType.F16,
        var other => throw new InvalidOperationException($"SHARPLIGHT_RECURRENT_STATE must be f32, bf16 or f16, got '{other}'."),
    };
}
