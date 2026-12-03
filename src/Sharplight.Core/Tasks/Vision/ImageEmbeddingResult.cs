namespace Sharplight.Vision;

/// <summary>The result of <see cref="IImageEmbedder.EmbedImageAsync"/> and <see cref="IImageEmbedder.EmbedTextAsync"/>.</summary>
/// <param name="Embedding">The embedding vector, <see cref="IImageEmbedder.Dimensions"/> entries (L2-normalized unless the request turned that off).</param>
public sealed record ImageEmbeddingResult(ReadOnlyMemory<float> Embedding);
