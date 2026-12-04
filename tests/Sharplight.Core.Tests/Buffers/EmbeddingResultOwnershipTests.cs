using Sharplight.Embeddings;
using Sharplight.Tests;
using Xunit;

namespace Sharplight.Core.Tests.Buffers;

/// <summary>The embedding owner results of #1515 (docs/api/buffers/embeddings.md): <see cref="TextEmbeddingResult"/>, <see cref="MultiVectorEmbedding"/> and <see cref="MultiVectorEmbeddingResult"/>.</summary>
public sealed class EmbeddingResultOwnershipTests
{
    [Fact]
    public void A_text_embedding_result_views_its_block_and_returns_it_on_dispose()
    {
        var pool = new CountingBufferPool();
        var block = pool.Rent<float>(7);
        float[] values = [1, 2, 3, 4, 5, 6, 7];
        values.CopyTo(block.Span);

        // Per-token rows of different lengths (pooling "none"): 3 + 0 + 4 floats.
        var result = new TextEmbeddingResult(block, [3, 0, 4], [3, 1, 4]);
        Assert.Equal(3, result.Embeddings.Count);
        Assert.Equal([1f, 2, 3], result.Embeddings[0].ToArray());
        Assert.True(result.Embeddings[1].IsEmpty);
        Assert.Equal([4f, 5, 6, 7], result.Embeddings[2].ToArray());
        Assert.Equal([3, 0, 4], result.Embeddings.Select(row => row.Length));
        Assert.Equal(8, result.TotalTokens);
        Assert.Throws<ArgumentOutOfRangeException>(() => result.Embeddings[3]);
        Assert.Equal(1, pool.Outstanding);

        result.Dispose();
        result.Dispose();
        Assert.True(result.IsDisposed);
        Assert.Equal(0, pool.Outstanding);
        Assert.Equal(1, pool.Returned);
        Assert.Throws<ObjectDisposedException>(() => result.Embeddings[0]);
    }

    [Fact]
    public void A_text_embedding_result_checks_its_lengths()
    {
        var pool = new CountingBufferPool();
        using var block = pool.Rent<float>(6);
        Assert.Throws<ArgumentException>(() => new TextEmbeddingResult(block, [3, 2], [1, 1]));
        Assert.Throws<ArgumentException>(() => new TextEmbeddingResult(block, [3, 3], [1]));
    }

    [Fact]
    public void A_text_embedding_result_over_caller_memory_owns_nothing()
    {
        float[] vector = [1, 2];
        var result = new TextEmbeddingResult([vector], [2]);
        result.Dispose();
        Assert.False(result.IsDisposed);
        Assert.Equal(vector, result.Embeddings[0].ToArray());
    }

    [Fact]
    public void A_multi_vector_result_disposes_its_embeddings()
    {
        var pool = new CountingBufferPool();
        var first = new MultiVectorEmbedding(pool.RentCopy<float>([1, 0, 0, 1]), 2, [5, 6]);
        var second = new MultiVectorEmbedding(pool.RentCopy<float>([0.6f, 0.8f]), 2);
        var result = new MultiVectorEmbeddingResult([first, second], [2, 1]);
        Assert.Equal(2, pool.Outstanding);
        Assert.Equal(2, first.Count);
        Assert.Equal([0f, 1], first.Vector(1).ToArray());
        Assert.Equal(1.4f, LateInteraction.MaxSim(first, second), 5);

        result.Dispose();
        result.Dispose();
        Assert.Equal(0, pool.Outstanding);
        Assert.True(first.IsDisposed);
        Assert.Equal(2, first.Count);
        Assert.Throws<ObjectDisposedException>(() => first.Values);
        Assert.Throws<ObjectDisposedException>(() => second.Vector(0).Length);

        var kept = new MultiVectorEmbedding(new float[] { 1, 2 }, 2);
        kept.Dispose();
        Assert.False(kept.IsDisposed);
        Assert.Equal([1f, 2], kept.Values.ToArray());
    }
}
