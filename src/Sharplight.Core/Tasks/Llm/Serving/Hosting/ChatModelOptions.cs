using Sharplight.Llm.Serving.Chat;
using Sharplight.Models;

namespace Sharplight.Llm.Serving.Hosting;

/// <summary>
/// How a chat model is served: the engine that runs its requests (<see cref="Engine"/>), how many run at once and wait, speculation, media
/// input, and chat-service settings. Engine-specific tuning (continuous batching's slots, step budgets, prefix cache, ...) belongs to the engine
/// factory's own options (<see cref="BatchingEngineOptions"/>), not here.
/// </summary>
public sealed class ChatModelOptions
{
    /// <summary>
    /// The engine that runs the model's requests (<see cref="IGenerationEngineFactory"/>); null (default): the open sequential engine
    /// (<see cref="SequentialEngineFactory.Default"/>, one request at a time per session). Continuous batching is a Sharplight Server feature.
    /// </summary>
    public IGenerationEngineFactory? Engine { get; set; }

    /// <summary>
    /// Requests that run at the same time; null (default): the engine's own default (the sequential engine: 1; continuous batching: 4 slots).
    /// The sequential engine runs this many independent sessions side by side (each with its own KV cache and activations), never merging
    /// their sequences into one step.
    /// </summary>
    public int? MaxConcurrentRequests { get; set; }

    /// <summary>Requests that may wait for a free session before new ones are refused (<see cref="QueueFullException"/>, HTTP 429); default 256.</summary>
    public int MaxQueue { get; set; } = 256;

    /// <summary>
    /// KV budget of an engine whose sequences share one KV pool, in tokens (continuous batching's paged cache; null: the engine's default, 0: one
    /// contiguous cache per sequence). The sequential engine keeps one context per session and ignores it.
    /// </summary>
    public long? KvCacheTokens { get; set; }

    /// <summary>Longest time a request may take from submission to its end (null: unbounded); requests may set their own.</summary>
    public TimeSpan? DefaultTimeout { get; set; }

    /// <summary>Longest time a request may wait in the queue (null: unbounded); requests may set their own.</summary>
    public TimeSpan? DefaultQueueTimeout { get; set; }

    /// <summary>Called on an engine thread when a request ended (logging, accounting); must not block or throw.</summary>
    public Action<FinishedRequest>? RequestFinished { get; set; }

    /// <summary>
    /// Serve image input for a model with a vision tower (default on): its decoder is compiled from the multimodal graph and its vision encoder
    /// is loaded with it (both counted in the model's footprint). Off: text only (image parts are rejected).
    /// </summary>
    public bool RgbImage { get; set; } = true;
    /// <summary>
    /// Serve audio input for a model with chat audio input (<see cref="LlmModel.SupportsAudio"/>, default on): as <see cref="RgbImage"/>, with
    /// the audio tower loaded beside the decoder. Off: audio parts are rejected.
    /// </summary>
    public bool AudioInput { get; set; } = true;
    /// <summary>
    /// Speak answers in the model's own voice when its speech models lie beside it (default on; MiniCPM-o 4.5's TTS GGUF and token2wav set,
    /// <see cref="ModelImporterCatalog.FindPairedModels"/>): they load on the first spoken answer, on the model's first device (its fallback
    /// device when that has no room left by then), and their memory is part of what the host admits the model with. Off: the paired models
    /// are not looked for and take no memory. Ignored when <see cref="ModelServiceOptions.SpeechOutput"/> is set.
    /// </summary>
    public bool OwnVoice { get; set; } = true;

    /// <summary>Provider name of segment-worker devices (<c>Sharplight.Distributed.RemoteProvider.ProviderName</c>).</summary>
    internal const string RemoteProviderName = "remote";

    /// <summary>Provider name of the native CPU provider.</summary>
    internal const string CpuProviderName = "cpu";

    /// <summary>Name reported by the API is the registration name; the other settings (chat template override, tool formats, default max tokens) apply.</summary>
    public ModelServiceOptions Service { get; set; } = new();

    /// <summary>
    /// Where the model's own voice (MiniCPM-o 4.5's speech models found beside it, <see cref="ModelServiceOptions.SpeechOutput"/>) saves the voices it takes from
    /// recordings (<see cref="IChatSpeechOutput.CreateVoiceAsync"/>) and finds saved ones by name; <see langword="null"/> (default) keeps them in memory.
    /// Hosting sets the application's library (<c>StorageLayout</c>'s <c>voices</c> folder, shared with Studio).
    /// </summary>
    public Speech.VoiceLibrary? VoiceLibrary { get; set; }
    /// <summary>
    /// N-gram (prompt lookup) speculation: draft tokens per step copied from the sequence's own context where its last tokens occurred before,
    /// verified by the model in one pass; 0 (default) for none. Used for models without a draft head, or when <see cref="MtpDraftTokens"/> is 0.
    /// The decoder is then sized for the verification rows (drafts + 1 per speculating sequence), and models with recurrent state get their
    /// recurrent ops compiled for rollback of rejected drafts.
    /// </summary>
    public int NgramDraftTokens { get; set; }
    /// <summary>
    /// Multi-token-prediction speculation: drafts per step from the model's own MTP or block-draft head, 0 (default) for none. Takes
    /// precedence over <see cref="NgramDraftTokens"/> for models that have a draft head (<see cref="LlmModel.HasDraftHead"/>); others fall back to it.
    /// </summary>
    public int MtpDraftTokens { get; set; }
    /// <summary>
    /// With <see cref="MtpDraftTokens"/>: the smallest confidence a draft of a block drafter with a confidence head (DSpark) needs; a proposal
    /// ends before the first draft below it (llama.cpp <c>--spec-draft-p-min</c>). 0: off.
    /// </summary>
    public float DraftMinConfidence { get; set; }
}
