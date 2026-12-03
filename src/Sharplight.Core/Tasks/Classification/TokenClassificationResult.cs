namespace Sharplight.Classification;

/// <summary>The result of <see cref="ITokenClassifier.ClassifyAsync"/> for one text.</summary>
/// <param name="Entities">The labelled tokens or entities in text order, ignored labels left out.</param>
/// <param name="TokenCount">Tokens the model read for the text (special tokens of every window included).</param>
public sealed record TokenClassificationResult(IReadOnlyList<TextEntity> Entities, int TokenCount);
