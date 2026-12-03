using Sharplight.Tasks;

namespace Sharplight.Scoring;

/// <summary>
/// Span scoring (kind <see cref="Models.ModelKinds.SpanScoring"/>): decision models read a prompt that holds questions and their options, and
/// their span scoring head gives every option a score (see <see cref="Models.WellKnown.ScoreSpansGraph"/>; Clef, vLLM Decision 2.0). Like a
/// reranker it scores rather than generates, but it reads the question and option spans of one prompt instead of (query, document) pairs, so
/// a question's options see each other and the shared context. The prompt is given as <see cref="PromptSegment"/>s in the model's prompt
/// format, each tokenized on its own. Follows the task-client pattern of every model kind (<see cref="ITaskClient"/>); requests are
/// serialized.
/// </summary>
/// <example>
/// <code>
/// services.AddSpanScorer(o => { o.ModelPath = "Decision-2.0-Kai-0.6B.gguf"; o.Devices = [slot]; });
/// var scorer = provider.GetRequiredService&lt;ISpanScorer&gt;();
/// var result = await scorer.ScoreAsync([
///     new PromptSegment("Context:\nThe ticket says the app crashes on start.\n\nTask type: choice\nQuestion:\nWhich team?\nOptions:"),
///     new PromptSegment("\n&lt;option&gt;\n"), new PromptSegment("{\"description\":\"Mobile\",\"key\":\"mobile\"}\n&lt;/option&gt;", PromptSegmentRole.Option),
///     new PromptSegment("\n&lt;option&gt;\n"), new PromptSegment("{\"description\":\"Billing\",\"key\":\"billing\"}\n&lt;/option&gt;", PromptSegmentRole.Option),
///     new PromptSegment("\n\nSelect the single option best supported by the context and instructions.\nDecision:", PromptSegmentRole.Question),
/// ]);
/// int best = result.Best(question: 0);
/// </code>
/// </example>
public interface ISpanScorer : ITaskClient
{
    /// <summary>Longest prompt in tokens (<see cref="TaskLoadOptions.MaxBatchTokens"/>).</summary>
    public int MaxPromptTokens { get; }

    /// <summary>Most questions per prompt.</summary>
    public int MaxQuestions { get; }

    /// <summary>Most options per prompt (all questions together).</summary>
    public int MaxOptions { get; }

    /// <summary>
    /// The prompt format of the model's typed decisions (<see cref="SpanScorerDecisions.DecideAsync"/>), from its span head type; <see langword="null"/>
    /// when the head type has no known format.
    /// </summary>
    public DecisionPromptFormat? DecisionFormat { get; }

    /// <summary>
    /// The calibration of the model's typed decisions (answer temperatures, score biases; <see cref="DecisionPrompts.Answer"/>), from the model;
    /// <see cref="DecisionCalibration.None"/> when it brings none (and for scorers that do not implement it).
    /// </summary>
    public DecisionCalibration DecisionCalibration => DecisionCalibration.None;

    /// <summary>
    /// Scores the options of a prompt in one forward pass. The segments are tokenized one by one (BOS first when the tokenizer adds one) and
    /// the question and option segments become spans; an option belongs to the last question before it, or to the first question after it
    /// when it comes before any question (a prompt that lists the options before the question, such as Decision 2.0's).
    /// </summary>
    /// <param name="segments">The prompt, segment by segment.</param>
    /// <param name="options">Tokenization options, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Cancels the request before it runs.</param>
    /// <returns>One score per option, in option order.</returns>
    /// <exception cref="ArgumentException">
    /// A question or option segment has no tokens, a question has no option, or the prompt exceeds <see cref="MaxPromptTokens"/>,
    /// <see cref="MaxQuestions"/> or <see cref="MaxOptions"/>.
    /// </exception>
    public Task<SpanScoringResult> ScoreAsync(IReadOnlyList<PromptSegment> segments, SpanScoringOptions? options = null, CancellationToken cancellationToken = default);
}
