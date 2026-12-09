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
    /// Text embedders and rerankers: the longest input in tokens (<see cref="Tasks.TaskLoadOptions.MaxSequenceLength"/>, #2707); built-in default: the
    /// model's own maximum (Qwen3-Embedding: 32,768), which may exceed <see cref="BatchTokens"/> (the packed graph is then compiled for that many rows and
    /// a longer input runs in a pass of its own). A lower value saves the activations of the longer pass. Other models ignore it.
    /// </summary>
    public int? MaxSequenceLength { get; set; }

    /// <summary>
    /// Requests of a chat model that run at the same time (independent sessions of the sequential engine; built-in default 1); the concurrent conversations of a speech-to-speech model
    /// and the concurrent live transcriptions of a speech-recognition model (one client each over the shared weights; built-in default 1).
    /// </summary>
    public int? Slots { get; set; }

    /// <summary>Paged KV cache of a chat model: KV budget, in tokens, of engines with a shared pool (the sequential engine ignores it); unset reserves the full context per slot.</summary>
    public long? KvCacheTokens { get; set; }

    /// <summary>Element type of the KV cache (<c>f16</c>, <c>f32</c>, <c>q8_0</c>, <c>f8e4m3_b32</c>, <c>q4_0</c>); unset = the model's default.</summary>
    public string? KvCacheType { get; set; }

    /// <summary>Vision projector file of a chat model that has none of its own.</summary>
    public string? Projector { get; set; }

    /// <summary>
    /// Vision chat models: the most tokens one image becomes, the bound the vision encoder is compiled for (<see cref="Llm.LlmLoadOptions.ImageTokens"/>'s
    /// <c>MaxTokens</c>; larger images are scaled down to fit); built-in default: the model's own pixel budget, at most 1,024. Requests'
    /// <c>detail: "high"</c> uses this bound. Other models ignore it.
    /// </summary>
    public int? ImageTokens { get; set; }

    /// <summary>
    /// Vision chat models: the token budget of images whose detail is <c>auto</c> (no <c>detail</c> and no per-image limit in the request;
    /// <see cref="Llm.Serving.Chat.ModelServiceOptions.DefaultImageTokens"/>), within <see cref="ImageTokens"/>; built-in default: the compiled bound. Lets a host
    /// compile a large bound for document pages while ordinary chat images stay small. Other models ignore it.
    /// </summary>
    public int? DefaultImageTokens { get; set; }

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
    /// Routed-expert settings (split from their layers; opt-in with <see cref="CpuOffload"/> left on disk and read on demand, cache size, reader,
    /// ...; see <see cref="Tasks.ExpertOptions"/>). A model's members override the defaults' member by member. JSON:
    /// <c>"experts": { "onDisk": true, "cache": "24G", "readDepth": 32 }</c>.
    /// </summary>
    public HostedExpertOptions? Experts { get; set; }

    /// <summary>
    /// Precision of the products of f32-weight matmuls, convolutions and attention: <c>strict</c> (built-in default, as accurate as f32), <c>fast</c>
    /// (TF32-class, opt-in), <c>reduced</c> (plain f16 products, opt-in) or <c>full</c> (f32-accurate activations for f16 / bf16 weights too); see
    /// <see cref="Tasks.TaskLoadOptions.MatrixPrecision"/>. The toggle <c>SHARPLIGHT_MATRIX_PRECISION</c> overrides it.
    /// </summary>
    public Runtime.MatrixPrecision? MatrixPrecision { get; set; }

    /// <summary>
    /// Batch-invariant serving (<see cref="Llm.LlmLoadOptions.BatchInvariant"/>, #1453): a serving step chooses its attention form per sequence
    /// instead of per step (CUDA), so a sequence's logits depend less on the requests beside it; matmul forms are not covered yet. Default false.
    /// The toggle <c>SHARPLIGHT_BATCH_INVARIANT=0|1</c> overrides it.
    /// </summary>
    public bool? BatchInvariant { get; set; }

    /// <summary>
    /// Overrides of the engine's performance defaults (bf16 residual stream, bf16 intermediate stores, fused attention gate; see
    /// <see cref="Runtime.PerformanceOptions"/>, #1966). A model's members override the defaults' member by member; unset members keep the
    /// engine's default. JSON: <c>"performance": { "bf16ResidualStream": false }</c>.
    /// </summary>
    public HostedPerformanceOptions? Performance { get; set; }

    /// <summary>
    /// What loading an <c>.slm</c> package does with its stored graphs: <c>auto</c> (built-in default; rebuilt from the package's weights and metadata
    /// when the load options or a newer builder call for it and it can be), <c>stored</c> (always the stored graphs) or <c>rebuild</c> (always rebuilt;
    /// fails when the package cannot be); see <see cref="Models.AdapterOptions.PackageGraphs"/>. Other model files ignore it.
    /// </summary>
    public Models.PackageGraphs? PackageGraphs { get; set; }

    /// <summary>
    /// Where speech recognizers with a log-mel front end compute their features: <c>auto</c> (built-in default; the graph when the model's
    /// first device is a CUDA GPU, otherwise the host), <c>host</c> or <c>graph</c> (on the model's devices); see
    /// <see cref="Tasks.TaskLoadOptions.AudioFeatureExtraction"/>. Other models ignore it. The toggle <c>SHARPLIGHT_AUDIO_FEATURES</c> overrides it.
    /// </summary>
    public Tasks.AudioFeatureExtraction? AudioFeatureExtraction { get; set; }

    /// <summary>
    /// Prepare a task model's clients as part of its load (built-in default <c>true</c>): compile the graphs a request runs and run one short
    /// silent request (speech recognizers), so the first request after loading runs at warm speed; <c>false</c> leaves that to the first
    /// request; see <see cref="Tasks.TaskLoadOptions.WarmUp"/>. Chat models ignore it. The toggle <c>SHARPLIGHT_TASK_WARMUP</c> overrides it.
    /// </summary>
    public bool? WarmUp { get; set; }

    /// <summary>
    /// Speak a chat model's answers in its own voice when its speech models lie beside it (built-in default on; MiniCPM-o 4.5's TTS GGUF and
    /// token2wav set): their memory is admitted with the model and they load on the first spoken answer. <c>false</c>: they are not looked for
    /// and take no memory. See <see cref="Llm.Serving.Hosting.ChatModelOptions.OwnVoice"/>. Other models ignore it.
    /// </summary>
    public bool? OwnVoice { get; set; }

    /// <summary>
    /// A chat model's spoken answers: the longest the engine skips its steps while an answer's own voice works on its first audio
    /// (<see cref="Llm.Serving.Chat.ModelServiceOptions.SpokenFirstAudioHold"/>, #1424 / #1969); zero never holds, unset = the engine's default (1 s).
    /// A request's own <c>ChatSpokenAnswer.FirstAudioHold</c> wins; the toggle <c>SHARPLIGHT_SPOKEN_FIRST_AUDIO_HOLD_MS</c> overrides both for the process.
    /// JSON: a number of seconds, or a span such as <c>"500ms"</c>, <c>"1.5s"</c> or <c>"00:00:02"</c>. Other models ignore it.
    /// </summary>
    [JsonConverter(typeof(NullableSecondsTimeSpanJsonConverter))]
    public TimeSpan? SpokenFirstAudioHold { get; set; }

    /// <summary>
    /// Unload the model after it served nothing for this long (it reloads on demand); zero = never, as is unset (the built-in default). JSON: a number
    /// of seconds, or a span such as <c>"90s"</c>, <c>"10m"</c>, <c>"1h"</c> or <c>"00:10:00"</c>.
    /// </summary>
    [JsonConverter(typeof(NullableSecondsTimeSpanJsonConverter))]
    public TimeSpan? IdleTimeout { get; set; }

    /// <summary>Waiting requests per chat model before new ones are refused (HTTP 429; built-in default 64).</summary>
    public int? MaxQueue { get; set; }
}
