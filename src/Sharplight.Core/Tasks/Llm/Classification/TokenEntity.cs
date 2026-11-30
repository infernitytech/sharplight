namespace Sharplight.Llm.Classification;

/// <summary>One labelled token, word or entity of a <see cref="TokenClassification"/>.</summary>
/// <param name="Label">The label: the token's own (B-PER) with <see cref="TokenAggregation.None"/>, else the entity type without its B- / I- prefix (PER).</param>
/// <param name="Score">The label's probability; the mean over the merged tokens or words for an entity.</param>
/// <param name="Text">The covered text, <c>text[Start..End]</c>.</param>
/// <param name="Start">The first character in the input text.</param>
/// <param name="End">The character after the last one.</param>
/// <param name="TokenIndex">The position of the (first) token in the text's tokens, special tokens not counted.</param>
public sealed record TokenEntity(string Label, float Score, string Text, int Start, int End, int TokenIndex);
