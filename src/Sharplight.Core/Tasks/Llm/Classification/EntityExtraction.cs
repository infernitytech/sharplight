namespace Sharplight.Llm.Classification;

/// <summary>The result of <see cref="IEntityExtractor.ExtractAsync(IReadOnlyList{string}, IReadOnlyList{string}, EntityExtractionOptions?, CancellationToken)"/> for one text.</summary>
/// <param name="Entities">The entities in text order.</param>
/// <param name="TokenCount">Tokens the model read for the text (entity type prompts and special tokens of every window included).</param>
public sealed record EntityExtraction(IReadOnlyList<ExtractedEntity> Entities, int TokenCount);
