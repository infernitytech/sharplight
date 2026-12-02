using System.Text.Json;
using Sharplight.Architectures;
using Sharplight.Cuda;
using Sharplight.Llm.Embeddings;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Vulkan;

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
        { "tiny-random-deberta-v2-conv", "cpu" }, { "tiny-random-deberta-v2-conv", "vulkan" },
        { "tiny-random-deberta-v2-conv5", "cpu" }, { "tiny-random-deberta-v2-conv5", "vulkan" },
        { "deberta-v3-base", "cpu" }, { "deberta-v3-base", "vulkan" },
        { "deberta-v3-xsmall", "cpu" }, { "deberta-v3-xsmall", "vulkan" },
        { "EdgeCoder-31M", "cpu" }, { "EdgeCoder-31M", "vulkan" },
        { "deberta-v2-xlarge", "cpu" }, { "deberta-v2-xlarge", "vulkan" },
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

    /// <summary>
    /// Encoder throughput of deberta-v3-base (#275): <c>DEBERTA_BENCH_BATCH</c> sequences (32) of <c>DEBERTA_BENCH_TOKENS</c> tokens (512) in one
    /// pass, best of <c>DEBERTA_BENCH_RUNS</c> (5) after a warm-up. A/B the attention paths with <c>SHARPLIGHT_CPU_NO_TILED_SPANS=1</c> /
    /// <c>SHARPLIGHT_ATTN_DIS_FLASH=0</c>; the result is printed and written to accuracy-summary.txt.
    /// </summary>
    [Theory(Explicit = true)]
    [InlineData("cpu")]
    [InlineData("vulkan")]
    public void Throughput(string device)
    {
        string path = Env.Hf(Environment.GetEnvironmentVariable("DEBERTA_BENCH_MODEL") ?? "deberta-v3-base");
        Env.RequireModel(path);
        static int Setting(string name, int fallback) => int.TryParse(Environment.GetEnvironmentVariable(name), out int v) ? v : fallback;
        int batch = Setting("DEBERTA_BENCH_BATCH", 32);
        int length = Setting("DEBERTA_BENCH_TOKENS", 512);
        int runs = Setting("DEBERTA_BENCH_RUNS", 5);
        var options = new TaskLoadOptions { ModelPath = path, Devices = [Env.Device(device)] };
        TextEmbeddingLoadDefaults.Apply(options);
        options.MaxBatchTokens = batch * length;
        options.Adapter.EmbeddingPooling = "none";
        options.Adapter.EmbeddingNormalize = false;
        using var m = TaskModel.Load(TestHost.Loader, options);
        using var runner = TextEmbedderClient.Compile(m, WellKnown.EmbedGraph, WellKnown.EmbeddingsOutput);
        var sequences = Enumerable.Range(0, batch)
            .Select(s => new PackedSequence([.. Enumerable.Range(0, length).Select(i => 1000 + (i * 7 + s * 13) % 30000)])).ToArray();
        runner.Run(sequences);
        double best = double.MaxValue;
        for (int r = 0; r < runs; r++)
        {
            var watch = System.Diagnostics.Stopwatch.StartNew();
            runner.Run(sequences);
            best = Math.Min(best, watch.Elapsed.TotalMilliseconds);
        }

        string line = $"{batch} x {length} tokens: best {best:F1} ms, {batch * length / best * 1000:F0} tokens/s";
        Env.Summary[$"deberta-throughput {Path.GetFileName(path)} {device}"] = line;
        TestContext.Current.SendDiagnosticMessage(line);
        Console.WriteLine(line);
        PrintGpuProfile(runner, runs + 1);
    }

    /// <summary>
    /// With per-launch GPU timing on (<c>SHARPLIGHT_VK_PROFILE=2</c> / <c>SHARPLIGHT_CUDA_PROFILE=1</c>): prints the GPU time of a pass per kernel
    /// entry point (all launches, and the attention launches alone), averaged over <paramref name="passes"/> passes. Unlike the wall time it doesn't depend on the host's load.
    /// </summary>
    private static void PrintGpuProfile(PackedBatchRunner runner, int passes)
    {
        foreach (var segment in runner.Compiled.Segments)
        {
            Dictionary<string, (double Ms, int Count, double MinMs)> data = segment switch
            {
                VulkanSegment vulkan => vulkan.ProfileData,
                CudaSegment cuda => cuda.ProfileData,
                _ => [],
            };
            foreach (var group in data.GroupBy(e => (e.Key.StartsWith("attention", StringComparison.Ordinal) ? "attention " : "other ")
                + e.Key.Split(' ').Last(w => !w.StartsWith("T=", StringComparison.Ordinal))).OrderByDescending(g => g.Sum(e => e.Value.Ms)))
            {
                int launches = group.Sum(e => e.Value.Count);
                Console.WriteLine($"  gpu {group.Key}: {group.Sum(e => e.Value.Ms) / passes:F3} ms per pass, {launches / passes} launches, min {group.Min(e => e.Value.MinMs):F3} ms, "
                    + $"sum of minima {group.Sum(e => e.Value.MinMs):F3} ms ({group.Count()} keys)");
            }
        }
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
