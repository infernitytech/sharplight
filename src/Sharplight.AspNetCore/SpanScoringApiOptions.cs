using Sharplight.Scoring;

namespace Sharplight.AspNetCore;

/// <summary>
/// Default model and limits of the span scoring endpoints <c>/v1/score/spans</c> and <c>/v1/systemone</c>: the decision models (<see cref="ISpanScorer"/>) a host serves, by the
/// name clients pass as <c>model</c>, and the request limits. The models are registered with <c>AddSharplightSpanScorer</c>; its <c>configure</c>
/// callback and an instance registered in the container set the limits and the default.
/// </summary>
public sealed class SpanScoringApiOptions
{
    /// <summary>Span scorers by name, served on <c>/v1/score/spans</c> and <c>/v1/systemone</c>.</summary>
    internal Dictionary<string, ISpanScorer> SpanScorers { get; } = new(StringComparer.Ordinal);

    /// <summary>Span scorer used when a request names none or an unknown one while only one is registered (default: the first registered).</summary>
    public string? DefaultSpanScorer { get; set; }

    /// <summary>Most prompts in one request (<c>prompts</c>; each is one forward pass).</summary>
    public int MaxPrompts { get; set; } = 64;

    /// <summary>Most segments of one prompt.</summary>
    public int MaxSegments { get; set; } = 4096;

    /// <summary>Largest accepted request body (images of <c>/v1/systemone</c> come inline as data URLs).</summary>
    public long MaxRequestBodyBytes { get; set; } = 8 * 1024 * 1024;

    /// <summary>Largest decoded image of a <c>/v1/systemone</c> request (width · height); larger images are rejected before decoding.</summary>
    public long MaxImagePixels { get; set; } = 64L * 1024 * 1024;
}
