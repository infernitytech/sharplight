
namespace Sharplight.Embeddings.Tests;

/// <summary>
/// Late-interaction (ColBERT) and sparse (SPLADE) models against PyLate / colbert-ai and sentence-transformers SparseEncoder references
/// (Fixtures/*.json from Fixtures/make_retrieval_reference.py): identical token ids, per-vector cosine &gt; 0.999, MaxSim scores and
/// sparse weights within a small tolerance. Each model also runs from a converted <c>.slm</c> package. Skipped when a model is missing.
/// </summary>
public class RetrievalReferenceTests
{
    public static TheoryData<string, string, string> LateInteraction => new()
    {
        { "colbertv2.0", "hf", "cpu" }, { "colbertv2.0", "hf", "vulkan" }, { "colbertv2.0", "slm", "cpu" },
        { "answerai-colbert-small-v1", "hf", "cpu" }, { "answerai-colbert-small-v1", "hf", "vulkan" },
        { "GTE-ModernColBERT-v1", "hf", "cpu" }, { "GTE-ModernColBERT-v1", "hf", "vulkan" }, { "GTE-ModernColBERT-v1", "slm", "cpu" },
    };

    public static TheoryData<string, string, string> Sparse => new()
    {
        { "splade-cocondenser-ensembledistil", "hf", "cpu" }, { "splade-cocondenser-ensembledistil", "hf", "vulkan" },
        { "splade-cocondenser-ensembledistil", "slm", "cpu" },
        { "Splade_PP_en_v1", "hf", "cpu" }, { "Splade_PP_en_v1", "hf", "vulkan" },
        // DistilBERT + Router (inference-free SparseStaticEmbedding queries, double log1p).
        { "opensearch-neural-sparse-encoding-doc-v3-distill", "hf", "cpu" }, { "opensearch-neural-sparse-encoding-doc-v3-distill", "hf", "vulkan" },
        { "opensearch-neural-sparse-encoding-doc-v3-distill", "slm", "cpu" },
        { "opensearch-neural-sparse-encoding-doc-v2-mini", "hf", "cpu" }, { "opensearch-neural-sparse-encoding-doc-v2-mini", "hf", "vulkan" },
        { "opensearch-neural-sparse-encoding-multilingual-v1", "hf", "cpu" }, { "opensearch-neural-sparse-encoding-multilingual-v1", "hf", "vulkan" },
        // RoBERTa lm_head.
        { "granite-embedding-30m-sparse", "hf", "cpu" }, { "granite-embedding-30m-sparse", "hf", "vulkan" },
        // ModernBERT MLM head (decoder family).
        { "splade-ettin-encoder-17m-gooaq", "hf", "cpu" }, { "splade-ettin-encoder-17m-gooaq", "hf", "vulkan" }, { "splade-ettin-encoder-17m-gooaq", "slm", "cpu" },
        // Linkup SparseUp: logit shift, per-position top-k, prompts left out of the pooling, vocabulary folding.
        { "linkup-sparseup-embed-v2", "hf", "cpu" }, { "linkup-sparseup-embed-v2", "hf", "vulkan" }, { "linkup-sparseup-embed-v2", "slm", "cpu" },
    };

    /// <summary>The loaded clients (once per model, format and device).</summary>
    private static readonly Dictionary<(string, string), object> s_clients = [];

    private static T Load<T>(string model, string format, string device)
        where T : class, Tasks.ITaskClient
    {
        lock (s_clients)
        {
            if (!s_clients.TryGetValue((model + "/" + format, device), out var h))
            {
                string path = Env.Hf(model);
                if (format == "slm")
                {
                    string package = Path.Combine(Path.GetTempPath(), $"sharplight-retrieval-{model}.slm");
                    if (!File.Exists(package))
                    {
                        TestHost.Converter.Convert(path, package);
                    }

                    path = package;
                }

                s_clients[(model + "/" + format, device)] = h = TestHost.Load<T>(path, Env.Device(device), maxBatchTokens: 2048).Client;
            }

            return (T)h;
        }
    }

    [Theory, MemberData(nameof(LateInteraction))]
    public async Task ColBert(string model, string format, string device)
    {
        Env.Init();
        Env.RequireModel(Env.Hf(model));
        _ = Env.Device(device);
        var reference = Env.Reference(model);
        var m = Load<IMultiVectorEmbedder>(model, format, device);
        var queries = reference.GetProperty("queries").EnumerateArray().Select(t => t.GetString()!).ToList();
        var documents = reference.GetProperty("documents").EnumerateArray().Select(t => t.GetString()!).ToList();
        var ct = TestContext.Current.CancellationToken;
        var q = await m.EmbedAsync(queries, new MultiVectorEmbeddingOptions { InputType = EmbeddingInputType.Query }, ct);
        var d = await m.EmbedAsync(documents, cancellationToken: ct);

        double minCos = Compare(q.Embeddings, reference.GetProperty("query_tokens"), reference.GetProperty("query_vectors"), "query");
        minCos = Math.Min(minCos, Compare(d.Embeddings, reference.GetProperty("document_tokens"), reference.GetProperty("document_vectors"), "document"));

        double maxScoreError = 0;
        var scores = reference.GetProperty("scores").EnumerateArray().Select(Env.Floats).ToList();
        for (int i = 0; i < queries.Count; i++)
        {
            for (int j = 0; j < documents.Count; j++)
            {
                maxScoreError = Math.Max(maxScoreError, Math.Abs(Embeddings.LateInteraction.MaxSim(q.Embeddings[i], d.Embeddings[j]) - scores[i][j]));
            }
        }

        // The reranker view ranks documents like the reference scores.
        var reranked = await ((ITextReranker)m).RerankAsync(queries[0], documents, cancellationToken: ct);
        for (int j = 0; j < documents.Count; j++)
        {
            Assert.True(Math.Abs(reranked.Logits[j] - scores[0][j]) < 0.05, $"rerank logit {j}: {reranked.Logits[j]} vs {scores[0][j]}");
        }

        Env.Summary[$"colbert {model} {format} {device}"] = $"minCos={minCos:F6} maxScoreErr={maxScoreError:F5}";
        Assert.True(minCos > 0.999, $"min cosine similarity {minCos:F6}");
        Assert.True(maxScoreError < 0.05, $"max MaxSim error {maxScoreError:F5}");
    }

    private static double Compare(IReadOnlyList<MultiVectorEmbedding> actual, System.Text.Json.JsonElement tokens, System.Text.Json.JsonElement vectors, string what)
    {
        var refTokens = tokens.EnumerateArray().Select(Env.Ints).ToList();
        var refVectors = vectors.EnumerateArray().Select(e => e.EnumerateArray().Select(Env.Floats).ToList()).ToList();
        double minCos = 1;
        for (int i = 0; i < actual.Count; i++)
        {
            Assert.True(actual[i].TokenIds.SequenceEqual(refTokens[i]), $"{what} {i}: tokens [{string.Join(",", actual[i].TokenIds)}] vs [{string.Join(",", refTokens[i])}]");
            Assert.Equal(refVectors[i].Count, actual[i].Count);
            for (int t = 0; t < actual[i].Count; t++)
            {
                minCos = Math.Min(minCos, Env.Cosine(actual[i].Vector(t), refVectors[i][t]));
            }
        }

        return minCos;
    }

    [Theory, MemberData(nameof(Sparse))]
    public async Task Splade(string model, string format, string device)
    {
        Env.Init();
        Env.RequireModel(Env.Hf(model));
        _ = Env.Device(device);
        var reference = Env.Reference(model);
        var m = Load<ISparseEmbedder>(model, format, device);
        var texts = reference.GetProperty("texts").EnumerateArray().Select(t => t.GetString()!).ToList();
        var (minCos, maxError, nnz) = await CompareSparse(m, texts, reference.GetProperty("tokens"), reference.GetProperty("vectors"), query: false);
        string summary = $"minCos={minCos:F6} maxErr={maxError:F5} nnz0={nnz}";
        if (reference.TryGetProperty("query_vectors", out var queryVectors))
        {
            var (qCos, qError, qNnz) = await CompareSparse(m, texts, reference.GetProperty("query_tokens"), queryVectors, query: true);
            summary += $" query minCos={qCos:F6} maxErr={qError:F5} nnz0={qNnz}";
            minCos = Math.Min(minCos, qCos);
            maxError = Math.Max(maxError, qError);
        }

        Env.Summary[$"splade {model} {format} {device}"] = summary;
        Assert.True(minCos > 0.999, $"min cosine similarity {minCos:F6}");
        Assert.True(maxError < 0.02, $"max weight error {maxError:F5}");

        // Pruning keeps the largest weights.
        var pruned = await m.EmbedAsync([texts[0]], new SparseEmbeddingOptions { MaxEntries = 5 }, TestContext.Current.CancellationToken);
        var full = await m.EmbedAsync([texts[0]], cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(full.Embeddings[0].Top(5).Select(t => t.Index).Order(), pruned.Embeddings[0].Indices.ToArray());
    }

    private static async Task<(double MinCos, double MaxError, int Nnz0)> CompareSparse(ISparseEmbedder m, List<string> texts, System.Text.Json.JsonElement tokens,
        System.Text.Json.JsonElement vectors, bool query)
    {
        var options = new SparseEmbeddingOptions { InputType = query ? EmbeddingInputType.Query : EmbeddingInputType.Document };
        var refTokens = tokens.EnumerateArray().Select(Env.Ints).ToList();
        for (int i = 0; i < texts.Count; i++)
        {
            var actualTokens = ((SparseEmbedderClient)m).Tokenize(texts[i], options);
            Assert.True(actualTokens.SequenceEqual(refTokens[i]), $"{(query ? "query" : "document")} {i} tokenizes differently: [{string.Join(",", actualTokens)}] vs [{string.Join(",", refTokens[i])}]");
        }

        var r = await m.EmbedAsync(texts, options, TestContext.Current.CancellationToken);
        double maxError = 0;
        double minCos = 1;
        int i0 = 0;
        foreach (var e in vectors.EnumerateArray())
        {
            var expected = new SparseVector(Env.Ints(e.GetProperty("indices")), Env.Floats(e.GetProperty("values")));
            var actual = r.Embeddings[i0++];
            foreach (int index in expected.Indices.ToArray().Union(actual.Indices.ToArray()))
            {
                maxError = Math.Max(maxError, Math.Abs(expected[index] - actual[index]));
            }

            minCos = Math.Min(minCos, actual.Dot(expected) / Math.Sqrt(actual.Dot(actual) * expected.Dot(expected)));
        }

        return (minCos, maxError, r.Embeddings[0].Count);
    }
}
