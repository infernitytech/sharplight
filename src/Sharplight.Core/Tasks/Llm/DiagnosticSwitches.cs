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
/// <item><c>SHARPLIGHT_CONV_WINDOW_BF16=0|1</c>: bf16 (1) or f32 (0) causal-convolution windows whatever the recurrent state type, overriding
/// <see cref="Runtime.PerformanceOptions.Bf16ConvWindows"/> (#2415; read by <c>Runtime.ProcessOverrides</c>).</item>
/// <item><c>SHARPLIGHT_STEP_SNAPSHOTS=0</c>: recurrent-state snapshots for prefix caching are only copied after a step, so a snapshot
/// inside a prompt chunk cuts the chunk (<see cref="Serving.IBatchDecoder.SnapshotsInsideSteps"/> is false; for A/B measurements).</item>
/// <item><c>SHARPLIGHT_DEVICE_RESERVE_MIB=&lt;n&gt;</c>: device memory kept free on every device by a placement that
/// <see cref="Tasks.TaskLoadOptions.DeviceReserveBytes"/> leaves at its default (for measurements).</item>
/// <item><c>SHARPLIGHT_UNIFIED_MEMAVAILABLE=0</c> (#2869): integrated GPUs on Linux (CUDA, Vulkan; DGX Spark GB10, Jetson) count only the driver's free memory
/// instead of the host's MemAvailable (<see cref="DeviceMemoryInfo.StableAvailable"/>), so page cache counts as used again. A refused load
/// still names both figures. Read at the first memory query of an integrated device (Runtime.UnifiedMemory).</item>
/// <item><c>SHARPLIGHT_FP8_BLOCK_SCALED=1|0</c>: the block-scaled FP8 mode on (where the device has it) or off for every load of the
/// process, overriding <see cref="Tasks.TaskLoadOptions.DisabledFeatures"/> for <see cref="DeviceFeatures.BlockScaledFp8"/>.</item>
/// <item><c>SHARPLIGHT_PRUNE_ROWS=0</c>: token decode graphs compute every row in all layers, also in the last layers that write no state
/// (Gemma 4's KV-shared layers; by default they compute only the output rows, #1317). Read whenever a model's graphs are built.</item>
/// <item><c>SHARPLIGHT_MOSHI_WINDOWED_CODEC=1</c>: Moshi conversations encode and decode with the windowed Mimi graphs (up to 128 frames of encoder context per
/// chunk) instead of the streaming ones (#955), for A/B measurements. Read when a conversation starts.</item>
/// <item><c>SHARPLIGHT_SPEECH_CHUNK_LOG=1</c> (#2251): encoder-decoder speech recognizers that cut long recordings into overlapping chunks
/// (<see cref="Speech.WaveformChunking"/>) write each chunk's text and, per seam, the alignment chosen (words aligned, words kept of the earlier
/// chunk, words skipped of the later one) to stderr. Diagnostics only. Read once per process.</item>
/// <item><c>SHARPLIGHT_SPEECH_COMPACT_SILENCE=0</c> (#2871): encoder-decoder speech recognizers with timestamp tokens (Whisper) decode pauses of
/// 2 s and more at their full length instead of shortened to 1 s (<see cref="Speech.SilenceCompaction"/>), for A/B measurements. Read once per process.</item>
/// <item><c>SHARPLIGHT_SPEECH_ALTERNATE_MODE=0</c> (#2871): encoder-decoder speech recognizers with timestamp tokens keep a window whose text is a
/// decoding loop (compression ratio above 2.4) instead of decoding it again with the other timestamp mode, for A/B measurements. Read once per process.</item>
/// <item><c>SHARPLIGHT_SPEECH_CONTINUE_END=0</c> (#2888): encoder-decoder speech recognizers consume a window whose text ended before at least 1 s
/// of its loud audio whole, as the reference implementations do, instead of decoding on from the end of its last aligned word (Whisper's
/// "missing end"), for A/B measurements. Read once per process.</item>
/// <item><c>SHARPLIGHT_SPEECH_TIMING=1</c>: encoder-decoder speech recognizers (Whisper and its derivatives) write one report per request to
/// stderr: wall and device time of the features, the encoder, the decoder's first pass per window, its single-token steps and other passes,
/// and with <c>SHARPLIGHT_MTL_PROFILE=1</c> / <c>SHARPLIGHT_VK_PROFILE=1</c> the encoder's and decoder's GPU time per launch kind
/// (<see cref="Speech.SpeechStageTiming"/>, #1260). Reading device times waits for each run. Read when a recognizer compiles its graphs.</item>
/// <item><c>SHARPLIGHT_SPOKEN_FIRST_AUDIO_HOLD_MS=&lt;n&gt;</c> (#1424): process-wide measurement override of <see cref="Serving.Chat.ChatSpokenAnswer.FirstAudioHold"/> /
/// <see cref="Serving.Chat.ModelServiceOptions.SpokenFirstAudioHold"/> (default 1 s), the longest the engine skips its steps while the request is an answer whose
/// voice works on its first audio (<see cref="Serving.IHiddenStateSink.HoldsGeneration"/>); 0 never holds. Read in <c>Runtime.ProcessOverrides</c> when an answer is created (#1969).</item>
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
/// <item><c>SHARPLIGHT_RERANK_SHARED_PREFIX=0</c> (#2074): decoder rerankers (Qwen3-Reranker) compute the judging prompt, instruction and query in front
/// of every candidate instead of once per pass (prefix spans, <see cref="Graph.PrefixSpans"/>). A/B measurements only; peeked when a reranker is created.</item>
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

    /// <summary>
    /// False when decoder rerankers must not share the instruction and query prefix between candidates (<c>SHARPLIGHT_RERANK_SHARED_PREFIX=0</c>, #2074);
    /// peeked when a reranker is created, so a test can compare both in one process (<see cref="FeatureToggles.Set"/>).
    /// </summary>
    public static bool RerankerSharedPrefix => FeatureToggles.ParseBool(FeatureToggles.Peek("SHARPLIGHT_RERANK_SHARED_PREFIX")) is not false;

    /// <summary>The device reserve forced for the process in bytes, or null (<c>SHARPLIGHT_DEVICE_RESERVE_MIB</c>).</summary>
    public static long? DeviceReserve { get; } = FeatureToggles.ReadLong("SHARPLIGHT_DEVICE_RESERVE_MIB") is { } mib && mib >= 0 ? mib << 20 : null;

    /// <summary>False when device sampling is disabled for the process.</summary>
    public static bool DeviceSampling { get; } = FeatureToggles.ReadBool("SHARPLIGHT_DEVICE_SAMPLING") is not false;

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
