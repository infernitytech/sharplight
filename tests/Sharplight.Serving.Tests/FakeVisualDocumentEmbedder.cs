using Sharplight.Embeddings;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tokenizers;
using Sharplight.Vision;

namespace Sharplight.Serving.Tests;

/// <summary>A ColPali stand-in: an image is one 4-float vector per row of pixels, (width, height, red, green of the row's first pixel); texts as <see cref="FakeMultiVectorEmbedder"/>.</summary>
internal sealed class FakeVisualDocumentEmbedder : IVisualDocumentEmbedder
{
    private readonly FakeMultiVectorEmbedder _texts = new();

    public TaskClientMetadata Metadata { get; } = new(ModelKinds.MultiVectorEmbedding, "fake-colpali", "fake");
    public int Dimensions => _texts.Dimensions;
    public int QueryLength => _texts.QueryLength;
    public int DocumentLength => _texts.DocumentLength;
    public int MaxSequenceLength => _texts.MaxSequenceLength;

    /// <summary>Images per call.</summary>
    public List<int> ImageCalls { get; } = [];

    public ITokenizer Tokenizer => _texts.Tokenizer;

    public Task<MultiVectorEmbeddingResult> EmbedAsync(IReadOnlyList<string> texts, MultiVectorEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
        => _texts.EmbedAsync(texts, options, cancellationToken);

    public Task<MultiVectorEmbeddingResult> EmbedImagesAsync(IReadOnlyList<ImageInput> images, CancellationToken cancellationToken = default)
    {
        ImageCalls.Add(images.Count);
        return Task.FromResult(new MultiVectorEmbeddingResult([.. images.Select(Embed)], [.. images.Select(image => image.Height)]));
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose() => _texts.Dispose();

    private static MultiVectorEmbedding Embed(ImageInput image)
        => new(Enumerable.Range(0, image.Height).SelectMany(y => new float[] { image.Width, image.Height, image.Rgb.Span[3 * image.Width * y], image.Rgb.Span[(3 * image.Width * y) + 1] }).ToArray(), 4);
}
