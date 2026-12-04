using Sharplight.Llm;

namespace Sharplight.AspNetCore;

/// <summary>
/// Defaults and limits of one request, from the <see cref="IModelEndpointResolver"/> (e.g. per endpoint or per model alias); a value the
/// request gives wins within the limits. Null values fall back to <see cref="SharplightServerOptions"/>.
/// </summary>
public sealed record SharplightRequestDefaults
{
    /// <summary>
    /// Fixed sampling parameters for the fields a request leaves out, replacing the model's recommended sampling and the server's defaults
    /// as a whole (a field not set here takes <see cref="SamplingOptions"/>' own default, e.g. the whole vocabulary). Prefer
    /// <see cref="SamplingOverrides"/>.
    /// </summary>
    public SamplingOptions? Sampling { get; init; }

    /// <summary>
    /// Sampling fields that replace, one by one, what a request that leaves them out would otherwise get (#1409): <see cref="Sampling"/>, else
    /// the server's defaults (the model's recommended sampling over <see cref="SamplingDefaults.Fallback"/>, see
    /// <see cref="SharplightServerContext.DefaultSampling"/>). E.g. an endpoint that only sets a temperature keeps the model's top-k / top-p / min-p.
    /// </summary>
    public SamplingDefaults? SamplingOverrides { get; init; }

    /// <summary>Generated tokens when the request names no limit.</summary>
    public int? MaxTokens { get; init; }

    /// <summary>Upper bound on generated tokens; larger (or unlimited) requests are cut to it.</summary>
    public int? MaxTokensLimit { get; init; }

    /// <summary>Total time budget per request (queue + generation).</summary>
    public TimeSpan? RequestTimeout { get; init; }

    /// <summary>System prompt put first when the request's messages have no system message (chat APIs), or null.</summary>
    public string? SystemPrompt { get; init; }

    /// <summary>Default of the requests' <c>response_format_hint</c> (see <see cref="SharplightServerOptions.ResponseFormatHint"/>), or null.</summary>
    public bool? ResponseFormatHint { get; init; }

    /// <summary>These defaults with every unset value taken from <paramref name="fallback"/>.</summary>
    /// <param name="fallback">The defaults to fall back to, or null.</param>
    /// <returns>The merged defaults.</returns>
    public SharplightRequestDefaults Over(SharplightRequestDefaults? fallback) => fallback is null ? this : new SharplightRequestDefaults
    {
        Sampling = Sampling ?? fallback.Sampling,
        SamplingOverrides = SamplingOverrides is null ? fallback.SamplingOverrides : SamplingOverrides.Over(fallback.SamplingOverrides),
        MaxTokens = MaxTokens ?? fallback.MaxTokens,
        MaxTokensLimit = MaxTokensLimit ?? fallback.MaxTokensLimit,
        RequestTimeout = RequestTimeout ?? fallback.RequestTimeout,
        SystemPrompt = SystemPrompt ?? fallback.SystemPrompt,
        ResponseFormatHint = ResponseFormatHint ?? fallback.ResponseFormatHint,
    };
}
