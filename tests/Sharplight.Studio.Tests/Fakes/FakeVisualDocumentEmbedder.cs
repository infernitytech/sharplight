using Sharplight.Llm.Embeddings;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>A ColPali stand-in: an image is <see cref="Rows"/> copies of the axis its first byte names; images wider than 200 pixels are refused. Texts as <see cref="FakeMultiVectorEmbedder"/>.</summary>
internal sealed class FakeVisualDocumentEmbedder : IVisualDocumentEmbedder
{
    /// <summary>Vectors per image.</summary>
    public const int Rows = 1030;

    private readonly FakeMultiVectorEmbedder _texts = new();

    public TaskClientMetadata Metadata { get; } = new(ModelKinds.MultiVectorEmbedding, "fake-colpali", "fake");

    public int Dimensions => _texts.Dimensions;

    public int QueryLength => _texts.QueryLength;

    public int DocumentLength => _texts.DocumentLength;

    public int MaxSequenceLength => _texts.MaxSequenceLength;

    /// <summary>Images embedded so far.</summary>
    public int Images { get; private set; }

    public int[] Tokenize(string text, bool query, MultiVectorEmbeddingOptions? options = null) => _texts.Tokenize(text, query, options);

    public Task<MultiVectorEmbeddingResult> EmbedQueriesAsync(IReadOnlyList<string> queries, MultiVectorEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
        => _texts.EmbedQueriesAsync(queries, options, cancellationToken);

    public Task<MultiVectorEmbeddingResult> EmbedDocumentsAsync(IReadOnlyList<string> documents, MultiVectorEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
        => _texts.EmbedDocumentsAsync(documents, options, cancellationToken);

    public Task<MultiVectorEmbeddingResult> EmbedImagesAsync(IReadOnlyList<ImageInput> images, CancellationToken cancellationToken = default)
    {
        if (images.Any(image => image.Width > 100 * image.Height))
        {
            throw new ArgumentException("Too many rows.");
        }

        Images += images.Count;
        return Task.FromResult(new MultiVectorEmbeddingResult([.. images.Select(Embed)], [.. images.Select(_ => Rows)]));
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose() => _texts.Dispose();

    private MultiVectorEmbedding Embed(ImageInput image)
    {
        var values = new float[Rows * Dimensions];
        for (int row = 0; row < Rows; row++)
        {
            values[(row * Dimensions) + (image.Rgb.Span[0] % Dimensions)] = 1;
        }

        return new MultiVectorEmbedding(values, Dimensions);
    }
}
