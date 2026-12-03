namespace Sharplight.Scoring;

/// <summary>
/// The answer to one <see cref="DecisionQuestion"/> (llama.cpp's <c>/v1/systemone</c> answer). Probabilities are a softmax over the scores of the
/// question's options, in the order the model scores them.
/// </summary>
/// <param name="Id">The id of the question.</param>
/// <param name="Kind">Its kind.</param>
/// <param name="Probabilities">The probability of every option by key.</param>
/// <param name="Choice">The most probable option (choice questions), else <see langword="null"/>.</param>
/// <param name="Score">The expected level, Σ level · p (score questions), else <see langword="null"/>.</param>
/// <param name="Legend">The levels and their descriptions (score questions), else <see langword="null"/>.</param>
/// <param name="Confidence">How sure the model is, 0 to 1 (choice and score questions), else <see langword="null"/>.</param>
/// <param name="ProbabilityTrue">The probability of "true" (yes/no questions), else <see langword="null"/>.</param>
public sealed record DecisionAnswer(
    string Id, QuestionKind Kind, IReadOnlyList<KeyValuePair<string, double>> Probabilities, string? Choice = null, double? Score = null,
    IReadOnlyList<DecisionOption>? Legend = null, double? Confidence = null, double? ProbabilityTrue = null);
