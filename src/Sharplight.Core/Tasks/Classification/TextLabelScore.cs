namespace Sharplight.Classification;

/// <summary>One label of a <see cref="TextClassificationResult"/>.</summary>
/// <param name="Index">The label index: its position in <see cref="ITextClassifier.Labels"/>, or in the zero-shot candidates.</param>
/// <param name="Label">The label name.</param>
/// <param name="Score">The probability (softmax) or independent confidence (sigmoid), in 0..1; the logit itself with <see cref="ClassifierScoring.None"/>.</param>
/// <param name="Logit">The raw model output the score was computed from (zero-shot: the entailment logit).</param>
public sealed record TextLabelScore(int Index, string Label, float Score, float Logit);
