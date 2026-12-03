using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Embeddings.Tests;

/// <summary>Scoring helpers of the retrieval clients (no model needed).</summary>
public class RetrievalMathTests
{
    [Fact]
    public void MaxSim_sums_the_best_match_of_every_query_vector()
    {
        var query = new MultiVectorEmbedding(new float[] { 1, 0, 0, 1 }, 2);
        var document = new MultiVectorEmbedding(new float[] { 0.6f, 0.8f, 1, 0, 0, -1 }, 2);
        Assert.Equal(1f + 0.8f, LateInteraction.MaxSim(query, document), 5);
        Assert.Equal(0f, LateInteraction.MaxSim(query, new MultiVectorEmbedding(ReadOnlyMemory<float>.Empty, 2)));
        Assert.Throws<ArgumentException>(() => LateInteraction.MaxSim(query, new MultiVectorEmbedding(new float[] { 1, 2, 3 }, 3)));
    }

    [Fact]
    public void MaxSim_dot_product_handles_lengths_beyond_one_vector_register()
    {
        var a = Enumerable.Range(0, 37).Select(i => (float)i).ToArray();
        var b = Enumerable.Range(0, 37).Select(i => 1f / (i + 1)).ToArray();
        float expected = a.Zip(b, (x, y) => x * y).Sum();
        Assert.Equal(expected, LateInteraction.MaxSim(new MultiVectorEmbedding(a, 37), new MultiVectorEmbedding(b, 37)), 3);
    }

    [Fact]
    public void Sparse_vectors_from_dense_prune_and_dot()
    {
        var v = SparseVector.FromDense([0, 2, 0, 0.5f, 3, 0]);
        Assert.Equal([1, 3, 4], v.Indices.ToArray());
        Assert.Equal(2f, v[1]);
        Assert.Equal(0f, v[2]);
        var top = SparseVector.FromDense([0, 2, 0, 0.5f, 3, 0], maxEntries: 2);
        Assert.Equal([1, 4], top.Indices.ToArray());
        Assert.Equal(2f * 2 + 3f * 3, v.Dot(top));
        Assert.Equal([(4, 3f), (1, 2f)], v.Top(2));
        Assert.Throws<ArgumentException>(() => new SparseVector([2, 1], [1, 1]));
    }

    [Fact]
    public void Sparse_vectors_copy_the_callers_arrays()
    {
        int[] indices = [1, 4];
        float[] values = [2, 3];
        var v = new SparseVector(indices, values);
        indices[1] = 9;
        values[1] = 7;
        Assert.Equal([1, 4], v.Indices.ToArray());
        Assert.Equal(3f, v[4]);
        Assert.Equal(0f, v[9]);
    }

    [Fact]
    public void Encoder_kinds_load_with_the_encoder_defaults()
    {
        foreach (string kind in new[] { ModelKinds.TextEmbedding, ModelKinds.TextReranking, ModelKinds.SparseEmbedding, ModelKinds.MultiVectorEmbedding,
            ModelKinds.TextClassification, ModelKinds.ZeroShotClassification, ModelKinds.TokenClassification, ModelKinds.EntityExtraction, ModelKinds.SpanScoring })
        {
            var options = TaskLoadOptions.ForKind(kind);
            Assert.Equal(EncoderLoadDefaults.MaxBatchTokens, options.MaxBatchTokens);
            Assert.Equal(WeightStorage.HalfOnGpu, options.WeightStorage);
        }

        var plain = TaskLoadOptions.ForKind(ModelKinds.ImageGeneration);
        Assert.Equal(new TaskLoadOptions().MaxBatchTokens, plain.MaxBatchTokens);
        Assert.Equal(new TaskLoadOptions().WeightStorage, plain.WeightStorage);
        Assert.Equal(new TaskLoadOptions().MaxBatchTokens, TaskLoadOptions.ForKind(null).MaxBatchTokens);
    }

    [Fact]
    public void Text_embedders_pick_the_prompt_of_the_input_type()
    {
        var prompts = new Dictionary<string, string> { ["query"] = "q: ", ["passage"] = "p: " };
        Assert.Equal("query", TextEmbedderClient.PromptName(prompts, EmbeddingInputType.Query));
        Assert.Equal("passage", TextEmbedderClient.PromptName(prompts, EmbeddingInputType.Document));
        Assert.Null(TextEmbedderClient.PromptName(prompts, null));
        Assert.Null(TextEmbedderClient.PromptName(new Dictionary<string, string>(), EmbeddingInputType.Query));
    }
}
