namespace Sharplight.Studio.Models;

/// <summary>One entity (or token) of a token classification as the Classify page stores it.</summary>
/// <param name="Label">The entity label (<c>PER</c>, <c>B-LOC</c>, ...).</param>
/// <param name="Score">The confidence, 0 to 1.</param>
/// <param name="Text">The text of the entity.</param>
/// <param name="Start">The index of its first character in the input.</param>
/// <param name="End">The index after its last character in the input.</param>
internal sealed record ClassificationEntityRecord(string Label, float Score, string Text, int Start, int End);
