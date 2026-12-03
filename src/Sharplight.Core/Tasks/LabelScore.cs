namespace Sharplight.Tasks;

/// <summary>One class of a classification result (<c>ImageClassification</c>, <c>AudioClassification</c>), best first in the result's list.</summary>
/// <param name="Index">The class index (the position of the label in the model's label list, or in the zero-shot candidates).</param>
/// <param name="Label">The class name, or the candidate text.</param>
/// <param name="Score">The probability (softmax models and zero-shot candidates) or independent confidence (sigmoid models), in 0..1.</param>
/// <param name="Logit">The raw model output (zero-shot: the scaled similarity) the score was computed from.</param>
public sealed record LabelScore(int Index, string Label, float Score, float Logit);
