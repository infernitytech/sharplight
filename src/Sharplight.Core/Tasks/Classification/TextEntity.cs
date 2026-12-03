namespace Sharplight.Classification;

/// <summary>
/// One labelled piece of an input text: an entity of an <see cref="EntityExtractionResult"/>, or a token, word or entity of a
/// <see cref="TokenClassificationResult"/>.
/// </summary>
/// <param name="Label">
/// The label. Entity extraction: the entity type as the caller named it. Token classification: the token's own label (B-PER) with
/// <see cref="TokenAggregation.None"/>, else the entity type without its B- / I- prefix (PER).
/// </param>
/// <param name="Score">
/// The label's probability: for entity extraction the sigmoid of the span's logit, for token classification the label's probability (the
/// mean over the merged tokens or words for an entity).
/// </param>
/// <param name="Text">The covered text, <c>text[Start..End]</c>.</param>
/// <param name="Start">The first character in the input text.</param>
/// <param name="End">The character after the last one.</param>
/// <param name="TokenIndex">
/// Token classification: the position of the (first) token in the text's tokens, special tokens not counted. Null for entity extraction
/// (its spans are words, not tokens).
/// </param>
public sealed record TextEntity(string Label, float Score, string Text, int Start, int End, int? TokenIndex = null);
