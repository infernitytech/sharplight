using System.Text.Json;
using Sharplight.Architectures;
using Sharplight.Llm.Embeddings;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// DeBERTa-v2 / v3 (<c>deberta-v2</c>, issue #196) against transformers (Fixtures/deberta-*.json from Fixtures/make_deberta_reference.py):
/// identical token ids, then the last hidden states / token classifier logits of sampled rows or the sequence classifier logits of
/// (premise, hypothesis) pairs, all sequences of a model packed into one pass. Skipped when a model is missing.
/// </summary>
public class DebertaTests
{
    public static TheoryData<string, string> RowModels => new()
    {
        { "tiny-random-deberta-v2-v2", "cpu" }, { "tiny-random-deberta-v2-v2", "vulkan" },
        { "tiny-random-deberta-v2-c2p", "cpu" }, { "tiny-random-deberta-v2-c2p", "vulkan" },
        { "deberta-v3-base", "cpu" }, { "deberta-v3-base", "vulkan" },
        { "deberta-v3-xsmall", "cpu" }, { "deberta-v3-xsmall", "vulkan" },
        { "EdgeCoder-31M", "cpu" }, { "EdgeCoder-31M", "vulkan" },
    };

    public static TheoryData<string, string> PairModels => new()
    {
        { "tiny-random-deberta-v2-v3", "cpu" }, { "tiny-random-deberta-v2-v3", "vulkan" },
        { "DeBERTa-v3-base-mnli-fever-anli", "cpu" }, { "DeBERTa-v3-base-mnli-fever-anli", "vulkan" },
    };

    private static TaskModel Load(string path, string device)
    {
        var options = new TaskLoadOptions { ModelPath = path, Devices = [Env.Device(device)], MaxBatchTokens = 2048 };
        TextEmbeddingLoadDefaults.Apply(options);
        options.MaxBatchTokens = 2048;
        options.Adapter.EmbeddingPooling = "none";
        options.Adapter.EmbeddingNormalize = false;
        return TaskModel.Load(TestHost.Loader, options);
    }

    private static JsonElement Reference(string model) => Env.Reference("deberta-" + model);

    [Theory, MemberData(nameof(RowModels))]
    public void Rows_match_transformers(string model, string device)
    {
        string path = Env.Hf(model);
        Env.RequireModel(path);
        var reference = Reference(model);
        using var m = Load(path, device);
        var tokenizer = m.CreateTokenizer();
        var texts = reference.GetProperty("texts").EnumerateArray().Select(t => t.GetString()!).ToList();
        var tokens = reference.GetProperty("tokens").EnumerateArray().Select(Env.Ints).ToList();
        var different = Enumerable.Range(0, texts.Count).Where(i => !tokenizer.Encode(texts[i]).SequenceEqual(tokens[i])).ToList();
        int mismatches = different.Count;
        string firstDifference = different.Count == 0 ? ""
            : $" First: \"{texts[different[0]]}\" -> [{string.Join(", ", tokenizer.Encode(texts[different[0]]))}], transformers [{string.Join(", ", tokens[different[0]])}].";

        bool tokenLogits = reference.GetProperty("kind").GetString() == "token_logits";
        Assert.Equal(tokenLogits, m.Definition.Graphs.ContainsKey(WellKnown.TokenClassifyGraph));
        using var runner = TextEmbedderClient.Compile(m, tokenLogits ? WellKnown.TokenClassifyGraph : WellKnown.EmbedGraph,
            tokenLogits ? WellKnown.LogitsOutput : WellKnown.EmbeddingsOutput);
        var outputs = runner.Run([.. tokens.Select(t => new PackedSequence(t))]);
        int width = runner.OutputWidth;
        double maxRel = 0;
        double minCos = 1;
        var rows = reference.GetProperty("rows").EnumerateArray().Select(Env.Ints).ToList();
        var expected = reference.GetProperty("outputs").EnumerateArray().ToList();
        for (int s = 0; s < texts.Count; s++)
        {
            var refRows = expected[s].EnumerateArray().Select(Env.Floats).ToList();
            for (int r = 0; r < rows[s].Length; r++)
            {
                var got = outputs[s].AsSpan(rows[s][r] * width, width);
                double scale = refRows[r].Max(MathF.Abs);
                double err = 0;
                for (int c = 0; c < width; c++)
                {
                    err = Math.Max(err, Math.Abs(got[c] - refRows[r][c]));
                }

                maxRel = Math.Max(maxRel, err / scale);
                minCos = Math.Min(minCos, Env.Cosine(got, refRows[r]));
            }
        }

        Env.Summary[$"deberta {model} {device}"] = $"tokens-mismatch={mismatches} maxRelErr={maxRel:E2} minCos={minCos:F6}";
        Assert.True(mismatches == 0, $"{mismatches} texts tokenize differently from transformers.{firstDifference}");
        Assert.True(minCos > 0.9999 && maxRel < 1e-2, $"max |row - reference| / max |reference| = {maxRel:E2}, min cosine {minCos:F6}");
    }

    [Theory, MemberData(nameof(PairModels))]
    public void Pair_logits_match_transformers(string model, string device)
    {
        string path = Env.Hf(model);
        Env.RequireModel(path);
        var reference = Reference(model);
        using var m = Load(path, device);
        using var reranker = new TextRerankerClient(m);
        var pairs = reference.GetProperty("pairs").EnumerateArray().Select(p => (p[0].GetString()!, p[1].GetString()!)).ToList();
        var tokens = reference.GetProperty("tokens").EnumerateArray().Select(Env.Ints).ToList();
        var encoded = pairs.Select(p => reranker.Encode(p.Item1, p.Item2)).ToList();
        int mismatches = encoded.Where((e, i) => !e.Tokens.SequenceEqual(tokens[i])).Count();
        var logits = reranker.Runner.Run(encoded);
        var expected = reference.GetProperty("logits").EnumerateArray().Select(Env.Floats).ToList();
        double maxErr = 0;
        bool sameArgmax = true;
        for (int i = 0; i < pairs.Count; i++)
        {
            Assert.Equal(expected[i].Length, logits[i].Length);
            for (int c = 0; c < expected[i].Length; c++)
            {
                maxErr = Math.Max(maxErr, Math.Abs(logits[i][c] - expected[i][c]));
            }

            sameArgmax &= Array.IndexOf(logits[i], logits[i].Max()) == Array.IndexOf(expected[i], expected[i].Max());
        }

        var labels = reference.GetProperty("labels").EnumerateArray().Select(l => l.GetString()!).ToArray();
        Assert.Equal(labels, m.Definition.SourceMetadata[CanonicalKeys.ClassifierLabels] as string[]);
        Env.Summary[$"deberta {model} {device}"] = $"tokens-mismatch={mismatches} maxLogitErr={maxErr:E2}";
        Assert.True(mismatches == 0, $"{mismatches} pairs tokenize differently from transformers.");
        Assert.True(sameArgmax, "a pair's predicted label differs from transformers");
        Assert.True(maxErr < 2e-2, $"max |logit - reference| = {maxErr:E2}");
    }

    /// <summary>The engine's DeBERTa-v2 log buckets equal transformers' make_log_bucket_position for every distance up to ±1024.</summary>
    [Theory]
    [InlineData("tiny-random-deberta-v2-v3")]
    [InlineData("tiny-random-deberta-v2-c2p")]
    [InlineData("deberta-v3-base")]
    [InlineData("EdgeCoder-31M")]
    public void Log_buckets_match_transformers(string model)
    {
        string fixture = Path.Combine(AppContext.BaseDirectory, "Fixtures", "deberta-" + model + ".json");
        Assert.SkipUnless(File.Exists(fixture), $"no fixture {fixture}");
        var buckets = Reference(model).GetProperty("log_buckets");
        int size = buckets.GetProperty("buckets").GetInt32();
        int maxPosition = buckets.GetProperty("max_position").GetInt32();
        var values = buckets.GetProperty("values").EnumerateArray().Select(v => v.GetInt64()).ToArray();
        for (int i = 0; i < values.Length; i++)
        {
            long d = i - (values.Length - 1) / 2;
            Assert.True(DisentangledPositions.LogBucket(d, size, maxPosition) == values[i], $"distance {d}: {DisentangledPositions.LogBucket(d, size, maxPosition)} vs {values[i]}");
        }
    }
}
