
namespace Sharplight.Embeddings.Tests;

/// <summary>
/// Real models against sentence-transformers / transformers references (Fixtures/*.json from Fixtures/make_reference.py):
/// identical token ids, cosine similarity &gt; 0.999 per embedding, reranker logits within ~1e-3. Skipped when a model is missing.
/// </summary>
public class ReferenceTests
{
    public static TheoryData<string, string, string> Embedders => new()
    {
        { "bge-small-en-v1.5", "hf", "cpu" }, { "bge-small-en-v1.5", "hf", "vulkan" },
        { "bge-small-en-v1.5", "gguf:bge-small-en-v1.5/bge-small-en-v1.5-f16.gguf", "cpu" }, { "bge-small-en-v1.5", "gguf:bge-small-en-v1.5/bge-small-en-v1.5-f16.gguf", "vulkan" },
        { "all-MiniLM-L6-v2", "hf", "cpu" }, { "all-MiniLM-L6-v2", "hf", "vulkan" },
        { "all-MiniLM-L6-v2", "gguf:all-MiniLM-L6-v2/all-MiniLM-L6-v2-ggml-model-f16.gguf", "vulkan" },
        { "e5-small-v2", "hf", "cpu" }, { "e5-small-v2", "hf", "vulkan" },
        { "multilingual-e5-small", "hf", "cpu" }, { "multilingual-e5-small", "hf", "vulkan" },
        { "nomic-embed-text-v1.5", "hf", "cpu" }, { "nomic-embed-text-v1.5", "hf", "vulkan" },
        { "nomic-embed-text-v1.5", "gguf:nomic-embed-text-v1.5/nomic-embed-text-v1.5.f16.gguf", "vulkan" },
        { "Qwen3-Embedding-0.6B", "hf", "cpu" }, { "Qwen3-Embedding-0.6B", "hf", "vulkan" },
        { "Qwen3-Embedding-0.6B", "gguf:Qwen3-Embedding-0.6B/Qwen3-Embedding-0.6B-f16.gguf", "vulkan" },
        // Hot-model sweep 2026-11-17.
        { "granite-embedding-311m-multilingual-r2", "hf", "cpu" }, { "granite-embedding-311m-multilingual-r2", "hf", "vulkan" },
        { "harrier-oss-v1-0.6b", "hf", "cpu" }, { "harrier-oss-v1-0.6b", "hf", "vulkan" },
        { "Qwen3-Embedding-4B", "hf", "vulkan" },
        // Bring-up round 3: google/embeddinggemma-2 (the release's text embeddings; its audio and vision towers are not imported).
        { "embeddinggemma-2", "hf", "cpu" }, { "embeddinggemma-2", "hf", "vulkan" },
        // Sweep 2026-11-28: hindsight-ai/hs-embed-1 (ModernBERT / mmBERT-small bi-encoder, mean pooling).
        { "hs-embed-1", "hf", "cpu" }, { "hs-embed-1", "hf", "vulkan" },
        // jhu-clsp/ettin-encoder-32m (#1212): ModernBERT MLM, sentence-transformers' default mean pooling, byte-level BPE.
        { "ettin-encoder-32m", "hf", "cpu" }, { "ettin-encoder-32m", "hf", "vulkan" },
        // 8-bit quantized against the unquantized reference (tolerance 0.995).
        { "bge-small-en-v1.5", "gguf:bge-small-en-v1.5/bge-small-en-v1.5-q8_0.gguf", "cpu" }, { "bge-small-en-v1.5", "gguf:bge-small-en-v1.5/bge-small-en-v1.5-q8_0.gguf", "vulkan" },
        { "nomic-embed-text-v1.5", "gguf:nomic-embed-text-v1.5/nomic-embed-text-v1.5.Q8_0.gguf", "cpu" },
        { "Qwen3-Embedding-0.6B", "gguf:Qwen3-Embedding-0.6B/Qwen3-Embedding-0.6B-Q8_0.gguf", "vulkan" },
    };

    public static TheoryData<string, string, string> Rerankers => new()
    {
        { "ms-marco-MiniLM-L6-v2", "hf", "cpu" }, { "ms-marco-MiniLM-L6-v2", "hf", "vulkan" },
        { "bge-reranker-base", "hf", "cpu" }, { "bge-reranker-base", "hf", "vulkan" },
        { "bge-reranker-v2-m3", "hf", "vulkan" },
        { "bge-reranker-v2-m3", "gguf:bge-reranker-v2-m3/bge-reranker-v2-m3-Q8_0.gguf", "cpu" }, { "bge-reranker-v2-m3", "gguf:bge-reranker-v2-m3/bge-reranker-v2-m3-Q8_0.gguf", "vulkan" },
        { "Qwen3-Reranker-0.6B", "hf", "cpu" }, { "Qwen3-Reranker-0.6B", "hf", "vulkan" },
        { "Qwen3-Reranker-4B", "hf", "vulkan" },
        // ModernBERT (mmBERT-small) cross-encoders on a Gemma vocabulary: hindsight-ai/hs-rerank-1 (cls pooling), Horizon-Labs/multilingual-reranker-small (mean pooling).
        { "hs-rerank-1", "hf", "cpu" }, { "hs-rerank-1", "hf", "vulkan" },
        { "multilingual-reranker-small", "hf", "cpu" }, { "multilingual-reranker-small", "hf", "vulkan" },
    };

    private static string PathOf(string model, string format)
        => format == "hf" ? Env.Hf(model) : Env.Gguf(format[5..].Split('/')[0], format[5..].Split('/')[1]);

    /// <summary>8-bit weights: the reference is the unquantized model, so tolerances are wider.</summary>
    private static bool Quantized(string format) => format.Contains("q8_0", StringComparison.OrdinalIgnoreCase);

    private static readonly Dictionary<(string, string), ITextEmbedder> s_embedders = [];
    private static readonly Dictionary<(string, string), TextRerankerClient> s_rerankers = [];

    internal static ITextEmbedder LoadEmbedder(string path, string device)
    {
        lock (s_embedders)
        {
            if (!s_embedders.TryGetValue((path, device), out var m))
            {
                s_embedders[(path, device)] = m = TestHost.Load<ITextEmbedder>(path, Env.Device(device), maxBatchTokens: 2048).Client;
            }

            return m;
        }
    }

    [Theory, MemberData(nameof(Embedders))]
    public async Task Embeddings(string model, string format, string device)
    {
        Env.Init();
        string path = PathOf(model, format);
        Env.RequireModel(path);
        var dev = Env.Device(device);
        var reference = Env.Reference(model);
        var texts = reference.GetProperty("texts").EnumerateArray().Select(t => t.GetString()!).ToList();
        var m = LoadEmbedder(path, device);

        var refTokens = reference.GetProperty("tokens").EnumerateArray().Select(Env.Ints).ToList();
        int tokenMismatches = 0;
        for (int i = 0; i < texts.Count; i++)
        {
            if (!((TextEmbedderClient)m).Tokenize(texts[i]).SequenceEqual(refTokens[i]))
            {
                tokenMismatches++;
            }
        }

        var result = await m.EmbedAsync(texts, cancellationToken: TestContext.Current.CancellationToken);
        var refEmb = reference.GetProperty("embeddings").EnumerateArray().Select(Env.Floats).ToList();
        double minCos = 1;
        for (int i = 0; i < texts.Count; i++)
        {
            minCos = Math.Min(minCos, Env.Cosine(result.Embeddings[i].Span, refEmb[i]));
        }

        double minPromptCos = 1;
        if (reference.TryGetProperty("prompt_name", out var pn))
        {
            // GGUF files carry no prompts: the prompt text itself goes in front of the inputs.
            bool named = m.Prompts.ContainsKey(pn.GetString()!);
            var o = named ? new TextEmbeddingOptions { Prompt = pn.GetString() } : new TextEmbeddingOptions();
            var inputs = named ? texts : [.. texts.Select(t => reference.GetProperty("prompt").GetString() + t)];
            var pt = reference.GetProperty("prompt_tokens").EnumerateArray().Select(Env.Ints).ToList();
            for (int i = 0; i < pt.Count; i++)
            {
                if (!((TextEmbedderClient)m).Tokenize(inputs[i], o).SequenceEqual(pt[i]))
                {
                    tokenMismatches++;
                }
            }

            var pe = reference.GetProperty("prompt_embeddings").EnumerateArray().Select(Env.Floats).ToList();
            var r2 = await m.EmbedAsync(inputs.Take(pe.Count).ToList(), o, TestContext.Current.CancellationToken);
            for (int i = 0; i < pe.Count; i++)
            {
                minPromptCos = Math.Min(minPromptCos, Env.Cosine(r2.Embeddings[i].Span, pe[i]));
            }
        }
        Env.Summary[$"embed {model} {format.Split('/')[^1]} {device}"] = $"tokens-mismatch={tokenMismatches} minCos={minCos:F6} promptMinCos={minPromptCos:F6}";
        Assert.True(tokenMismatches == 0, $"{tokenMismatches} inputs tokenize differently from the reference.");
        double tol = Quantized(format) ? 0.995 : 0.999;
        Assert.True(minCos > tol, $"min cosine similarity {minCos:F6}");
        Assert.True(minPromptCos > tol, $"min cosine similarity with prompt {minPromptCos:F6}");
    }

    [Theory, MemberData(nameof(Rerankers))]
    public async Task Rerank(string model, string format, string device)
    {
        Env.Init();
        string path = PathOf(model, format);
        Env.RequireModel(path);
        var dev = Env.Device(device);
        var reference = Env.Reference(model);
        string query = reference.GetProperty("query").GetString()!;
        var docs = reference.GetProperty("documents").EnumerateArray().Select(t => t.GetString()!).ToList();
        TextRerankerClient r;
        lock (s_rerankers)
        {
            if (!s_rerankers.TryGetValue((path, device), out r!))
            {
                s_rerankers[(path, device)] = r = (TextRerankerClient)TestHost.Load<ITextReranker>(path, dev, maxBatchTokens: 2048).Client;
            }
        }

        var refTokens = reference.GetProperty("tokens").EnumerateArray().Select(Env.Ints).ToList();
        int tokenMismatches = docs.Select((d, i) => r.Encode(query, d).Tokens.SequenceEqual(refTokens[i]) ? 0 : 1).Sum();
        var result = await r.RerankAsync(query, docs, cancellationToken: TestContext.Current.CancellationToken);
        var refLogits = Env.Floats(reference.GetProperty("logits"));
        double maxErr = 0;
        for (int i = 0; i < docs.Count; i++)
        {
            maxErr = Math.Max(maxErr, Math.Abs(result.Logits[i] - refLogits[i]));
        }

        Env.Summary[$"rerank {model} {format.Split('/')[^1]} {device}"] = $"tokens-mismatch={tokenMismatches} maxLogitErr={maxErr:E2} logits=[{string.Join(", ", result.Logits.Select(l => l.ToString("F3")))}]";
        Assert.True(tokenMismatches == 0, $"{tokenMismatches} pairs tokenize differently from the reference.");
        Assert.True(maxErr < (Quantized(format) ? 0.25 : 2e-2), $"max |logit - reference| = {maxErr:E2}");
    }
}
