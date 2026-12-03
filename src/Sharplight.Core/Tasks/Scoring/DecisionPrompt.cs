namespace Sharplight.Scoring;

/// <summary>One rendered prompt of a <see cref="DecisionRequest"/> (<see cref="DecisionPrompts.Render"/>).</summary>
/// <param name="Segments">The prompt for <see cref="ISpanScorer.ScoreAsync"/>.</param>
/// <param name="Questions">The indices (in <see cref="DecisionRequest.Questions"/>) of the questions it holds, in prompt order.</param>
/// <param name="Options">The options of each of those questions in the order the model scores them.</param>
public sealed record DecisionPrompt(IReadOnlyList<PromptSegment> Segments, IReadOnlyList<int> Questions, IReadOnlyList<IReadOnlyList<DecisionOption>> Options);
