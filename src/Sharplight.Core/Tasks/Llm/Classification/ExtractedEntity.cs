namespace Sharplight.Llm.Classification;

/// <summary>One entity of an <see cref="EntityExtraction"/>.</summary>
/// <param name="Label">The entity type, as the caller named it.</param>
/// <param name="Score">The probability of the span being an entity of the type (sigmoid of the model's logit).</param>
/// <param name="Text">The covered text, <c>text[Start..End]</c>.</param>
/// <param name="Start">The first character in the input text.</param>
/// <param name="End">The character after the last one.</param>
public sealed record ExtractedEntity(string Label, float Score, string Text, int Start, int End);
