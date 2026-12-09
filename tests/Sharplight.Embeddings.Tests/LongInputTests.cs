using Microsoft.Extensions.DependencyInjection;
using Sharplight.Tasks;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// Inputs longer than the batch tokens (#2707): text embedders and rerankers read up to the model's own maximum
/// (<see cref="EncoderLoadDefaults.ResolveSequenceLength"/>, lowered by <see cref="TaskLoadOptions.MaxSequenceLength"/>), not up to
/// <see cref="TaskLoadOptions.MaxBatchTokens"/>: their packed graph is compiled for the longest input and such an input runs in a pass of its own,
/// while shorter inputs keep sharing passes of the batch tokens. Each long input's result must equal the one of a load whose batch holds it.
/// </summary>
public sealed class LongInputTests
{
    private static readonly string TinyDecoderEmbedder = Env.Gguf("", "tiny-random-llama-embed-f32.gguf");

    private static (TaskModel Model, TClient Client) Load<TClient>(string path, int maxBatchTokens, int maxSequenceLength = 0)
        where TClient : class, ITaskClient
    {
        var options = new TaskLoadOptions { ModelPath = path, Devices = [Env.Device("cpu")] };
        EncoderLoadDefaults.Apply(options);
        options.MaxBatchTokens = maxBatchTokens;
        options.MaxSequenceLength = maxSequenceLength;
        var model = TaskModel.Load(TestHost.Loader, options, TestContext.Current.CancellationToken);
        try
        {
            return (model, TestHost.Services.GetRequiredService<TaskClientProvider>().Create<TClient>(model));
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    private static int[] Tokens(int count, int vocab, int seed) => [.. Enumerable.Range(0, count).Select(i => 1 + ((i * 7919) + seed * 104729) % (vocab - 1))];

    /// <summary>
    /// A decoder embedder (llama-embed, context 256) loaded with 32 batch tokens embeds a 200-token input whole, in the same call as short inputs that
    /// still share passes, and cuts a 300-token input at its context; the vectors equal a load with 512 batch tokens.
    /// </summary>
    [Fact]
    public async Task A_decoder_embedder_reads_its_whole_context_beyond_the_batch_tokens()
    {
        Assert.SkipUnless(File.Exists(TinyDecoderEmbedder), $"Model not found: {TinyDecoderEmbedder}");
        var ct = TestContext.Current.CancellationToken;
        var (model, client) = Load<ITextEmbedder>(TinyDecoderEmbedder, maxBatchTokens: 32);
        using var owned = model;
        using var embedder = client;
        Assert.Equal(256, embedder.MaxSequenceLength);
        var runner = ((TextEmbedderClient)embedder).Runner;
        Assert.Equal(256, runner.MaxBatchTokens);
        Assert.Equal(32, runner.PackTokens);

        int vocab = embedder.Tokenizer.VocabSize;
        IReadOnlyList<int>[] inputs = [Tokens(10, vocab, 1), Tokens(200, vocab, 2), Tokens(20, vocab, 3), Tokens(12, vocab, 4), Tokens(300, vocab, 5)];
        using var got = await embedder.EmbedTokensAsync(inputs, cancellationToken: ct);
        Assert.Equal([10, 200, 20, 12, 256], got.TokenCounts);

        var (wideModel, wideClient) = Load<ITextEmbedder>(TinyDecoderEmbedder, maxBatchTokens: 512);
        using var wideOwned = wideModel;
        using var wide = wideClient;
        for (int i = 0; i < inputs.Length; i++)
        {
            using var expected = await wide.EmbedTokensAsync([inputs[i]], cancellationToken: ct);
            var e = expected.Embeddings[0].ToArray();
            var g = got.Embeddings[i].ToArray();
            double scale = e.Max(MathF.Abs);
            double diff = e.Zip(g, (a, b) => (double)MathF.Abs(a - b)).Max();
            Assert.True(diff <= 1e-4 * scale, $"input {i}: max |diff| {diff:G4} (largest |value| {scale:G4})");
        }
    }

    /// <summary><see cref="TaskLoadOptions.MaxSequenceLength"/> lowers the longest input and the rows the graph is compiled for; longer inputs are cut or refused.</summary>
    [Fact]
    public async Task MaxSequenceLength_lowers_the_longest_input()
    {
        Assert.SkipUnless(File.Exists(TinyDecoderEmbedder), $"Model not found: {TinyDecoderEmbedder}");
        var ct = TestContext.Current.CancellationToken;
        var (model, client) = Load<ITextEmbedder>(TinyDecoderEmbedder, maxBatchTokens: 32, maxSequenceLength: 100);
        using var owned = model;
        using var embedder = client;
        Assert.Equal(100, embedder.MaxSequenceLength);
        Assert.Equal(100, ((TextEmbedderClient)embedder).Runner.MaxBatchTokens);

        int vocab = embedder.Tokenizer.VocabSize;
        using var cut = await embedder.EmbedTokensAsync([Tokens(101, vocab, 1)], cancellationToken: ct);
        Assert.Equal([100], cut.TokenCounts);
        await Assert.ThrowsAsync<ArgumentException>(() => embedder.EmbedTokensAsync([Tokens(101, vocab, 1)], new TextEmbeddingOptions { Truncate = false }, ct));

        // Above the model's own maximum the model's maximum holds.
        var (bigModel, bigClient) = Load<ITextEmbedder>(TinyDecoderEmbedder, maxBatchTokens: 32, maxSequenceLength: 4096);
        using var bigOwned = bigModel;
        using var big = bigClient;
        Assert.Equal(256, big.MaxSequenceLength);
    }

    /// <summary>
    /// Qwen3-Embedding-0.6B (causal, last-token pooling) with 64 batch tokens and a 1,024-token input limit embeds a ~300-token text as a load whose batch
    /// holds it; without a limit it reads its 32,768-token context.
    /// </summary>
    [Fact]
    public async Task Qwen3_embedding_embeds_a_text_longer_than_the_batch()
    {
        string path = Env.Hf("Qwen3-Embedding-0.6B");
        Env.RequireModel(path);
        var ct = TestContext.Current.CancellationToken;
        string text = string.Join(' ', Enumerable.Range(0, 60).Select(i => $"Sentence {i} talks about vectors, rivers and the city of Paris."));
        var (model, client) = Load<ITextEmbedder>(path, maxBatchTokens: 64, maxSequenceLength: 1024);
        using var owned = model;
        using var embedder = client;
        Assert.Equal(32768, EncoderLoadDefaults.ResolveSequenceLength(model.Definition, new TaskLoadOptions()));
        using var got = await embedder.EmbedAsync(["What is the capital of France?", text], cancellationToken: ct);
        Assert.InRange(got.TokenCounts[1], 300, 1024);

        var (wideModel, wideClient) = Load<ITextEmbedder>(path, maxBatchTokens: 1024, maxSequenceLength: 1024);
        using var wideOwned = wideModel;
        using var wide = wideClient;
        using var expected = await wide.EmbedAsync(["What is the capital of France?", text], cancellationToken: ct);
        for (int i = 0; i < 2; i++)
        {
            double cosine = Env.Cosine(got.Embeddings[i].Span, expected.Embeddings[i].Span);
            Assert.True(cosine > 0.99999, $"input {i}: cosine {cosine:G6}");
        }
    }

    /// <summary>Qwen3-Reranker-0.6B with 64 batch tokens scores a long document beside a short one as a load whose batch holds both.</summary>
    [Fact]
    public async Task Qwen3_reranker_scores_a_document_longer_than_the_batch()
    {
        string path = Env.Hf("Qwen3-Reranker-0.6B");
        Env.RequireModel(path);
        var ct = TestContext.Current.CancellationToken;
        string query = "Which river flows through Paris?";
        string[] documents =
        [
            "The Seine flows through Paris.",
            string.Join(' ', Enumerable.Range(0, 40).Select(i => $"Paragraph {i}: the Seine crosses Paris from east to west under many bridges.")),
        ];
        var (model, client) = Load<ITextReranker>(path, maxBatchTokens: 64, maxSequenceLength: 1024);
        using var owned = model;
        using var reranker = client;
        Assert.Equal(1024, reranker.MaxSequenceLength);
        var got = await reranker.RerankAsync(query, documents, cancellationToken: ct);
        Assert.True(got.TokenCounts[1] > 64, $"the long pair has {got.TokenCounts[1]} tokens");

        var (wideModel, wideClient) = Load<ITextReranker>(path, maxBatchTokens: 1024, maxSequenceLength: 1024);
        using var wideOwned = wideModel;
        using var wide = wideClient;
        var expected = await wide.RerankAsync(query, documents, cancellationToken: ct);
        Assert.Equal(expected.TokenCounts, got.TokenCounts);
        for (int i = 0; i < documents.Length; i++)
        {
            Assert.True(Math.Abs(expected.Logits[i] - got.Logits[i]) < 1e-3, $"document {i}: logit {got.Logits[i]} vs {expected.Logits[i]}");
        }
    }

    /// <summary>
    /// The footprint estimate counts the packed graph at its rows (#2707): Qwen3-Embedding-0.6B at its 32,768-token maximum holds more activations than with
    /// the input limited to the 8,192 batch tokens, and the hosting loader sizes text embedders from their graphs.
    /// </summary>
    [Fact]
    public void The_footprint_counts_the_longest_pass()
    {
        string path = Env.Hf("Qwen3-Embedding-0.6B");
        Env.RequireModel(path);
        var options = new TaskLoadOptions { ModelPath = path, Devices = [Env.Device("cpu")] };
        EncoderLoadDefaults.Apply(options);
        using var full = TaskModel.Load(TestHost.Loader, options, TestContext.Current.CancellationToken);
        var atMaximum = TextEmbedderClient.EstimateFootprint(full, Models.WellKnown.EmbedGraph) ?? throw new InvalidOperationException("no estimate");

        options = new TaskLoadOptions { ModelPath = path, Devices = [Env.Device("cpu")], MaxSequenceLength = EncoderLoadDefaults.MaxBatchTokens };
        EncoderLoadDefaults.Apply(options);
        using var capped = TaskModel.Load(TestHost.Loader, options, TestContext.Current.CancellationToken);
        var atBatch = TextEmbedderClient.EstimateFootprint(capped, Models.WellKnown.EmbedGraph) ?? throw new InvalidOperationException("no estimate");

        Env.Summary["footprint Qwen3-Embedding-0.6B"] = $"activations {atBatch.ActivationBytes >> 20} MiB at 8,192 rows, {atMaximum.ActivationBytes >> 20} MiB at 32,768; weights {atMaximum.WeightBytes >> 20} MiB";
        TestContext.Current.TestOutputHelper?.WriteLine(Env.Summary["footprint Qwen3-Embedding-0.6B"]);
        Assert.Equal(atBatch.WeightBytes, atMaximum.WeightBytes);
        Assert.True(atMaximum.ActivationBytes > 2 * atBatch.ActivationBytes, $"{atMaximum.ActivationBytes} vs {atBatch.ActivationBytes}");
    }
}
