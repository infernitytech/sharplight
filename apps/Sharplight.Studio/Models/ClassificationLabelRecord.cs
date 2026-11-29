namespace Sharplight.Studio.Models;

/// <summary>One label of a text classification as the Classify page stores it.</summary>
/// <param name="Label">The label.</param>
/// <param name="Score">The probability or confidence, 0 to 1 (a raw logit for a model without a score function).</param>
internal sealed record ClassificationLabelRecord(string Label, float Score);
