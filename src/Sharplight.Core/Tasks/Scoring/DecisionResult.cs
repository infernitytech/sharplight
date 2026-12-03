namespace Sharplight.Scoring;

/// <summary>The answers to a <see cref="DecisionRequest"/>.</summary>
/// <param name="Answers">One answer per question, in request order.</param>
/// <param name="InputTokens">Tokens of all prompts evaluated.</param>
public sealed record DecisionResult(IReadOnlyList<DecisionAnswer> Answers, int InputTokens);
