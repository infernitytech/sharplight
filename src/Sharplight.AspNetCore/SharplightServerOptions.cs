using Sharplight.Llm;

namespace Sharplight.AspNetCore;

/// <summary>
/// Settings of the HTTP server shared by every <c>MapSharplightServer</c> mapping (see <see cref="SharplightServerExtensions"/>): authentication, CORS,
/// request limits, default sampling and which host models are served. Which APIs a mapping exposes is set per mapping on <see cref="SharplightEndpointOptions"/>. Configure through the callback of <c>AddSharplightServer</c>.
/// </summary>
public sealed class SharplightServerOptions
{
    /// <summary>
    /// Accept the request field <c>cache_salt</c> (vLLM's prefix-cache salt) from clients; it narrows prefix-cache sharing within the
    /// request's scope (<see cref="SharplightRequestContext.CacheSalt"/>, <see cref="SharplightRequestContext.Scope"/>) and can never
    /// widen it. Off by default: a request carrying it is refused with 400, and the cache key is what the host sets.
    /// </summary>
    public bool AllowClientCacheSalt { get; set; }
    /// <summary>Accepted API keys (<c>Authorization: Bearer</c> or <c>x-api-key</c>). Empty = no authentication.</summary>
    public IList<string> ApiKeys { get; set; } = [];
    /// <summary>Allowed CORS origins ("*" for any). Empty = CORS headers are not sent.</summary>
    public IList<string> CorsOrigins { get; set; } = [];
    /// <summary>Largest accepted request body (images arrive base64 encoded in the body).</summary>
    public long MaxRequestBodyBytes { get; set; } = 32 * 1024 * 1024;
    /// <summary>Largest <c>n</c> a request may ask for.</summary>
    public int MaxChoices { get; set; } = 8;
    /// <summary>Total time budget per request (queue + generation); null = none.</summary>
    public TimeSpan? RequestTimeout { get; set; }
    /// <summary>
    /// Applied when a request leaves a sampling parameter out, for every model. Null (default): each model's recommended sampling
    /// (<see cref="Llm.Serving.Chat.ModelService.RecommendedSampling"/>: <c>generation_config.json</c>, GGUF <c>general.sampling.*</c>), its missing
    /// fields from <see cref="SamplingDefaults.Fallback"/> (llama.cpp's top-k 40, top-p 0.95, min-p 0.05, temperature 0.8). A request context's
    /// <see cref="SharplightRequestDefaults.Sampling"/> wins over both.
    /// </summary>
    public SamplingOptions? DefaultSampling { get; set; }
    /// <summary>
    /// Fields that replace the defaults above (<see cref="DefaultSampling"/>, else the model's recommended sampling) for requests that leave them out,
    /// e.g. <c>sharplight serve --temp</c>; null = none. Not applied over a request context's <see cref="SharplightRequestDefaults.Sampling"/>.
    /// </summary>
    public SamplingDefaults? SamplingOverrides { get; set; }
    /// <summary>
    /// Default of the requests' <c>response_format_hint</c>: false leaves the JSON instruction of <c>response_format</c> /
    /// <c>output_format</c> out of the system prompt (the grammar still enforces the format); null = each model's
    /// <see cref="Llm.Serving.Chat.ModelServiceOptions.ResponseFormatHint"/> (on unless the hosting settings turn it off).
    /// </summary>
    public bool? ResponseFormatHint { get; set; }
    /// <summary>How long shutdown waits for running requests to finish.</summary>
    public TimeSpan DrainTimeout { get; set; } = TimeSpan.FromSeconds(30);
    /// <summary>
    /// A request whose <c>model</c> names no registered model is answered by the default (first) chat model instead of a 404.
    /// On for a single-model server, where clients commonly send arbitrary names; off by default with several models.
    /// </summary>
    public bool UnknownModelFallsBackToDefault { get; set; }
    /// <summary>
    /// Which models of the host the endpoints expose (null = all): models it rejects are not listed and are answered like unknown
    /// names, so one <c>ModelHost</c> can be shared with other code (e.g. a desktop app's chat) while only some models are served.
    /// Evaluated per request. On-demand names (<c>ModelHostOptions.Resolve</c>) are passed through it before they are loaded.
    /// </summary>
    public Func<string, bool>? ModelFilter { get; set; }
    /// <summary>
    /// Drain the host's models when the server stops (default). Turn off when the <c>ModelHost</c> outlives the server and keeps
    /// being used (an embedding application that starts and stops the endpoints): draining stops the models' schedulers for good.
    /// </summary>
    public bool DrainModelsOnStop { get; set; } = true;
    /// <summary>
    /// <c>/health/ready</c> also counts registered but unloaded models (lazy, or unloaded when idle) as ready, as their next request
    /// loads them. Default off: ready means a model is resident, so a load balancer does not send traffic that would wait for a load.
    /// Turn on when the orchestrator routes only to ready instances and lazy models must still be reachable (else they never load).
    /// </summary>
    public bool ReadyWhenModelsLoadable { get; set; }

    /// <summary>
    /// Serve the host's task models (speech recognition on <c>/v1/audio/transcriptions</c>, speech synthesis on <c>/v1/audio/speech</c>,
    /// image generation on <c>/v1/images/generations</c>, time-series forecasting on <c>/v1/timeseries/forecast</c>, biological sequence models on <c>/v1/bio/embeddings</c>, <c>/v1/bio/predict</c>, <c>/v1/bio/variants</c>, <c>/v1/bio/contacts</c>, <c>/v1/bio/likelihood</c>, protein structure predictors on <c>/v1/bio/structure</c>, text, zero-shot and token classification on <c>/v1/classify</c>, <c>/v1/classify/zero-shot</c>, <c>/v1/classify/tokens</c>) and its embedding and reranking models, looked up in the host per request by
    /// the <c>model</c> field. The endpoints are mapped whether or not such a model is registered yet, so models loaded after the
    /// server started are reachable at once (an application that loads and unloads models while serving). Default off: the endpoints
    /// exist only for models registered when they are mapped.
    /// </summary>
    public bool ServeHostModels { get; set; }

    /// <summary>
    /// The speech synthesis model that speaks chat answers requested with <c>"modalities": ["text", "audio"]</c> on <c>/v1/chat/completions</c> when the request names
    /// none in <c>audio.model</c>: a synthesizer registered with <c>AddSharplightSpeechSynthesizer</c> or (with <see cref="ServeHostModels"/>) a host model of that
    /// name. <see langword="null"/> (default) = the default registered synthesizer, if any.
    /// </summary>
    public string? ChatSpeechModel { get; set; }

    /// <summary>
    /// The voice activity model whose speech probabilities split OpenAI Realtime transcription sessions into turns (<c>/v1/realtime</c>, <c>server_vad</c>; #1786) when the
    /// client names none (<c>turn_detection.model</c> / <c>?vad_model=</c>) and the recognizer has no detector attached: a <c>voice-activity</c> model of the host (with
    /// <see cref="ServeHostModels"/>) or an <see cref="Audio.IVoiceActivityDetector"/> registered under that key. A name this server does not serve is skipped (the
    /// container's unkeyed detector, else the energy rule). The request context's <see cref="SharplightRequestContext.VoiceActivityModel"/> overrides it.
    /// </summary>
    public string? VoiceActivityModel { get; set; }

    /// <summary>
    /// The spoken-language identification model that names the language of transcription requests without one (no <c>language</c>, or <c>auto</c>) to recognizers
    /// that need one (#2876: <see cref="Speech.ISpeechRecognizer.RequiresLanguage"/>, e.g. Canary, Nemotron, Cohere Transcribe) on <c>/v1/audio/transcriptions</c>
    /// (upload and live WebSocket) and <c>/v1/realtime</c>: a <c>spoken-language-identification</c> model of the host (with <see cref="ServeHostModels"/>, e.g.
    /// SpeechBrain's ECAPA VoxLingua107) or an <see cref="Speech.ISpokenLanguageIdentifier"/> registered under that key. <see langword="null"/> (default) = the
    /// container's unkeyed identifier, if any; a name this server does not serve is skipped (such requests then fail as before). The request context's
    /// <see cref="SharplightRequestContext.LanguageIdentificationModel"/> overrides it.
    /// </summary>
    public string? LanguageIdentificationModel { get; set; }
}
