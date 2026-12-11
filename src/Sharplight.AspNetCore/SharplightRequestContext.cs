namespace Sharplight.AspNetCore;

/// <summary>
/// Who a request is for and what it may use, as the <see cref="IModelEndpointResolver"/> decides it per request: the isolation scope,
/// the principal, the visible models (aliases), defaults, allowed tools and the fair-share tenant. Read it in handlers with
/// <c>HttpContext.GetSharplightRequestContext()</c>.
/// </summary>
public sealed record SharplightRequestContext
{
    /// <summary>
    /// Opaque isolation scope (a tenant, a space, an endpoint): partitions the engine's prefix cache
    /// (<c>GenerationRequest.CachePartition</c>) so identical prompts of different scopes never share cache entries, and tags usage
    /// and metrics. Null is the single default scope.
    /// </summary>
    public string? Scope { get; init; }

    /// <summary>
    /// Additional prefix-cache key within the scope (<c>GenerationRequest.CacheSalt</c>, vLLM's <c>cache_salt</c>), e.g. per user when
    /// prompts of one scope's users must not share cached prefixes either. Null = none. A client-sent <c>cache_salt</c> (allowed by
    /// <see cref="SharplightServerOptions.AllowClientCacheSalt"/>) is appended to it.
    /// </summary>
    public string? CacheSalt { get; init; }

    /// <summary>Who sends the request (a user or key id from authentication), for usage records and stored state; null = anonymous.</summary>
    public string? Principal { get; init; }

    /// <summary>
    /// Who the request is charged to for fair queuing among requests of equal priority; null = derived from the scope and the
    /// client-supplied end-user id or the API key.
    /// </summary>
    public string? Tenant { get; init; }

    /// <summary>
    /// The models this request may use: the name clients send (alias) to the registered model name of the host. Null = every model the
    /// server exposes (<see cref="SharplightServerOptions.ModelFilter"/>). Names outside the map are answered with 404, as for unknown
    /// models; <c>/v1/models</c> lists only the aliases.
    /// </summary>
    public IReadOnlyDictionary<string, string>? Models { get; init; }

    /// <summary>The alias used when a request names no model (default: the first alias of the requested kind).</summary>
    public string? DefaultModel { get; init; }

    /// <summary>Defaults and limits of the request.</summary>
    public SharplightRequestDefaults? Defaults { get; init; }

    /// <summary>
    /// Defaults per model alias (the name clients send), applied over <see cref="Defaults"/> field by field once the request's model is
    /// known; the resolver does not need to read the request body. Null = <see cref="Defaults"/> for every model.
    /// </summary>
    public IReadOnlyDictionary<string, SharplightRequestDefaults>? ModelDefaults { get; init; }

    /// <summary>
    /// The speech synthesis model (a name of <see cref="Models"/> when that is set) that speaks chat answers requested with <c>"modalities": ["text", "audio"]</c>
    /// when the request names none in <c>audio.model</c> (#1060): a per-request <see cref="SharplightServerOptions.ChatSpeechModel"/>, which it overrides. Null = the
    /// server's option.
    /// </summary>
    public string? ChatSpeechModel { get; init; }

    /// <summary>
    /// The voice activity model (a name of <see cref="Models"/> when that is set) that splits OpenAI Realtime transcription sessions into turns when the client names
    /// none (#1786): a per-request <see cref="SharplightServerOptions.VoiceActivityModel"/>, which it overrides; used only where this host serves it. Null = the
    /// server's option.
    /// </summary>
    public string? VoiceActivityModel { get; init; }

    /// <summary>
    /// The spoken-language identification model (a name of <see cref="Models"/> when that is set) that names the language of transcription requests without one to
    /// recognizers that need one (#2876): a per-request <see cref="SharplightServerOptions.LanguageIdentificationModel"/>, which it overrides; used only where this
    /// host serves it. Null = the server's option.
    /// </summary>
    public string? LanguageIdentificationModel { get; init; }

    /// <summary>
    /// Creates a speech synthesizer for a name this host does not serve itself (neither a registered synthesizer nor a model of its host), or returns
    /// <see langword="null"/> for names it does not know: a cluster node whose speech-synthesis model runs on another node (#1181) returns a client that
    /// synthesizes there. Used by <c>/v1/audio/speech</c> and the spoken answers of <c>/v1/chat/completions</c> (also for <see cref="ChatSpeechModel"/>, which may
    /// name such a model although it is not in <see cref="Models"/>); the caller disposes the synthesizer after the response. The audio counts on this host like a
    /// local synthesizer's. Null = no remote synthesizers.
    /// </summary>
    public Func<string, Speech.ISpeechSynthesizer?>? RemoteSynthesizer { get; init; }

    /// <summary>
    /// The saved voices of this request (#1206): the library <c>/v1/audio/voices</c> creates, lists and deletes voices in and <c>/v1/audio/speech</c> and chat
    /// completions' <c>audio.voice</c> resolve saved names from, instead of the application's (a registered <see cref="Speech.VoiceLibrary"/> service, else
    /// <see cref="Storage.StorageLayout"/>'s <c>voices</c> folder). A multi-tenant host gives each tenant (space, endpoint) a library of its own, optionally bounded
    /// (<see cref="Speech.VoiceLibrary.MaxVoices"/>, <see cref="Speech.VoiceLibrary.MaxBytes"/>), so one tenant cannot list, use or delete another's voices.
    /// With a request library, chat models whose own voice keeps voices in a library of the model (MiniCPM-o 4.5, <c>ChatModelOptions.VoiceLibrary</c>, shared by
    /// every request of the model) take no voices over <c>/v1/audio/voices</c> (400). Null = the application's library.
    /// </summary>
    public Speech.VoiceLibrary? VoiceLibrary { get; init; }

    /// <summary>
    /// No saved voices for this request (#1225): <c>/v1/audio/voices</c> answers 404 and <c>/v1/audio/speech</c> and chat completions' <c>audio.voice</c> resolve
    /// no saved names, also not from the application's library (a registered <see cref="Speech.VoiceLibrary"/> service, <see cref="Storage.StorageLayout"/>'s
    /// <c>voices</c> folder), which <see cref="VoiceLibrary"/> = null falls back to. Takes precedence over <see cref="VoiceLibrary"/>. Not covered: a chat model's own
    /// voice (MiniCPM-o 4.5) speaks the voices of its model library (<c>ChatModelOptions.VoiceLibrary</c>, #1222).
    /// </summary>
    public bool SavedVoicesDisabled { get; init; }

    /// <summary>Names of the tools a request may declare; null = any, empty = none. Other tools are refused with 400.</summary>
    public IReadOnlySet<string>? AllowedTools { get; init; }

    /// <summary>Free data of the resolver (e.g. an endpoint or key id), passed on to usage observers and admission hooks.</summary>
    public IReadOnlyDictionary<string, object?> Properties { get; init; } = new Dictionary<string, object?>();
}
