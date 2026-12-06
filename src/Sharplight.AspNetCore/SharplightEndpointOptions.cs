namespace Sharplight.AspNetCore;

/// <summary>
/// Options of one <c>MapSharplightServer</c> call, so a host can map the APIs several times into different route groups (endpoints,
/// tenants) with their own APIs, authentication, resolver, admission and usage hooks. Every API switch is a plain flag here (on by default;
/// <see cref="SharplightServerOptions"/> holds no switches). Unset hooks fall back to the services registered in
/// the container, then to the defaults built from <see cref="SharplightServerOptions"/>.
/// </summary>
public sealed class SharplightEndpointOptions
{
    /// <summary>Map the OpenAI-compatible API (<c>/v1/chat/completions</c>, <c>/v1/responses</c>, <c>/v1/completions</c>, <c>/v1/models</c>). Default on.</summary>
    public bool OpenAi { get; set; } = true;

    /// <summary>Map the Anthropic-compatible API (<c>/v1/messages</c>, <c>/v1/messages/count_tokens</c>). Default on.</summary>
    public bool Anthropic { get; set; } = true;

    /// <summary>Map the embedding and rerank endpoints (when embedding or rerank models are registered or the host's models are served). Default on.</summary>
    public bool Retrieval { get; set; } = true;

    /// <summary>
    /// Map the audio endpoints <c>/v1/audio/transcriptions</c>, <c>/v1/audio/translations</c>, <c>/v1/audio/speech</c> and <c>/v1/audio/conversation</c> (when
    /// speech models are registered or the host's models are served). Default on.
    /// </summary>
    public bool Audio { get; set; } = true;

    /// <summary>Map the image endpoint <c>/v1/images/generations</c> (when image generators are registered or the host's models are served). Default on.</summary>
    public bool Images { get; set; } = true;

    /// <summary>Map the time-series forecasting endpoint <c>/v1/timeseries/forecast</c> (when forecasters are registered or the host's models are served). Default on.</summary>
    public bool TimeSeries { get; set; } = true;

    /// <summary>
    /// Map the biological sequence endpoints <c>/v1/bio/embeddings</c>, <c>/v1/bio/predict</c>, <c>/v1/bio/variants</c>, <c>/v1/bio/contacts</c>, <c>/v1/bio/likelihood</c> and <c>/v1/bio/structure</c> (when the host's models are served;
    /// models of kind <c>bio-sequence</c>). Default on.
    /// </summary>
    public bool Bio { get; set; } = true;

    /// <summary>
    /// Map the classification endpoints <c>/v1/classify</c>, <c>/v1/classify/zero-shot</c>, <c>/v1/classify/tokens</c> and <c>/v1/classify/entities</c> (when classifiers
    /// are registered or the host's models are served). Default on.
    /// </summary>
    public bool Classification { get; set; } = true;

    /// <summary>Map the span scoring endpoint <c>/v1/score/spans</c> of decision models (when span scorers are registered or the host's models are served). Default on.</summary>
    public bool SpanScoring { get; set; } = true;

    /// <summary>
    /// Map the typed decision endpoint <c>/v1/systemone</c> (llama.cpp's shape) of decision models (when span scorers are registered or the host's models
    /// are served). Default on.
    /// </summary>
    public bool Decisions { get; set; } = true;

    /// <summary>Map <c>/health</c>, <c>/health/live</c> and <c>/health/ready</c> (turn off for tenant route groups). Default on.</summary>
    public bool Operations { get; set; } = true;

    /// <summary>Map <c>/metrics</c> (Prometheus text format; turn off for tenant route groups). Default on.</summary>
    public bool Metrics { get; set; } = true;

    /// <summary>
    /// Map the admin endpoints (<c>GET /admin/models</c>, <c>POST /admin/models/{name}/load|unload</c>; turn off for tenant route groups). They need an API key
    /// when keys are configured, else a loopback caller. Default on.
    /// </summary>
    public bool Admin { get; set; } = true;

    /// <summary>Authentication of these endpoints; null = the registered <see cref="IApiKeyValidator"/>, else the server's API keys.</summary>
    public IApiKeyValidator? KeyValidator { get; set; }

    /// <summary>The per-request resolver of these endpoints; null = the registered one, else the default resolver (the server's models under their own names).</summary>
    public IModelEndpointResolver? Resolver { get; set; }

    /// <summary>The admission hook of these endpoints; null = the registered one, else none.</summary>
    public IRequestAdmission? Admission { get; set; }

    /// <summary>A usage observer of these endpoints, called in addition to the registered ones.</summary>
    public IUsageObserver? UsageObserver { get; set; }
}
