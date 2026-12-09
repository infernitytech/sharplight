using Sharplight.Embeddings;
using Sharplight.Tasks;
using Sharplight.Tokenizers;
using Sharplight.Vision;

namespace Sharplight.Serving.Tests;

/// <summary>A <see cref="FakeVisualDocumentEmbedder"/> that can fail its n-th image call (counted from the last reset of <see cref="FailAtCall"/>).</summary>
internal sealed class FailingVisualDocumentEmbedder : IVisualDocumentEmbedder
{
    private readonly FakeVisualDocumentEmbedder _inner = new();
    private int _failAt;
    private int _calls;

    public TaskClientMetadata Metadata => _inner.Metadata;
    public int Dimensions => _inner.Dimensions;
    public int QueryLength => _inner.QueryLength;
    public int DocumentLength => _inner.DocumentLength;
    public int MaxSequenceLength => _inner.MaxSequenceLength;
    public ITokenizer Tokenizer => _inner.Tokenizer;

    /// <summary>Images per call.</summary>
    public List<int> ImageCalls => _inner.ImageCalls;

    /// <summary>The image call (1-based, counted from now) that throws; 0 = none.</summary>
    public int FailAtCall
    {
        get => _failAt;
        set
        {
            _failAt = value;
            _calls = 0;
        }
    }

    public Task<MultiVectorEmbeddingResult> EmbedAsync(IReadOnlyList<string> texts, MultiVectorEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
        => _inner.EmbedAsync(texts, options, cancellationToken);

    public Task<MultiVectorEmbeddingResult> EmbedImagesAsync(IReadOnlyList<RgbImage> images, CancellationToken cancellationToken = default)
    {
        if (++_calls == _failAt)
        {
            throw new InvalidOperationException("Embedding failed.");
        }

        return _inner.EmbedImagesAsync(images, cancellationToken);
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose() => _inner.Dispose();
}
