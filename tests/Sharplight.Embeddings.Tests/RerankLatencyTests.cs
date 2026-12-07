using System.Diagnostics;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// One RAG rerank call (#2059): Qwen3-Reranker-0.6B over 50 candidates of 150-300 words (~15,500 tokens, the shape of Sharplight Server's
/// rerankCandidates 50 over 350-token chunks). Reports the pairs, tokens and forward passes, the wall time of each call and the GPU time of
/// one pass; <c>SHARPLIGHT_RERANK_PROFILE=1</c> adds the per-kernel profile of one call. Set <c>SHARPLIGHT_EMBED_BENCH=1</c> to run
/// (<c>SHARPLIGHT_EMBED_BENCH_DEVICE</c> = cpu or the GPU under test).
/// </summary>
public sealed class RerankLatencyTests(ITestOutputHelper output)
{
    private const string Query = "which river flows through the volcano region?";

    [Fact]
    public async Task Qwen3Reranker50Candidates()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_EMBED_BENCH") == "1", "Set SHARPLIGHT_EMBED_BENCH=1 to run.");
        string path = Env.Hf("Qwen3-Reranker-0.6B");
        Env.RequireModel(path);
        var dev = Env.Device(Environment.GetEnvironmentVariable("SHARPLIGHT_EMBED_BENCH_DEVICE") ?? "vulkan");
        var rng = new Random(7);
        string[] words = "river volcano bridge planet castle cheese railway current grain energy the of and in to a is was for on with as by at from".Split(' ');
        var docs = Enumerable.Range(0, 50).Select(_ => string.Join(' ', Enumerable.Range(0, rng.Next(150, 300)).Select(_ => words[rng.Next(words.Length)]))).ToList();
        var ct = TestContext.Current.CancellationToken;
        var (model, r) = TestHost.Load<ITextReranker>(path, dev);
        using (model)
        using (r)
        {
            var client = (TextRerankerClient)r;
            var runner = client.Runner;
            var seqs = docs.Select(d => client.Encode(Query, d)).ToList();
            int passes = (int)Math.Ceiling(seqs.Sum(s => s.Tokens.Length) / (double)runner.MaxBatchTokens);
            output.WriteLine($"{seqs.Count} pairs, {seqs.Sum(s => s.Tokens.Length)} tokens (longest {seqs.Max(s => s.Tokens.Length)}), "
                + $"~{passes} passes of at most {runner.MaxBatchTokens} tokens / {runner.MaxBatchSequences} sequences");
            var times = new List<double>();
            for (int i = 0; i < 10; i++)
            {
                var sw = Stopwatch.StartNew();
                await r.RerankAsync(Query, docs, null, ct);
                times.Add(sw.Elapsed.TotalMilliseconds);
            }

            runner.Run(seqs.Take(1).ToList());
            var segments = runner.Compiled.Segments.OfType<Runtime.IProfiledSegment>().ToList();
            output.WriteLine($"calls (ms): {string.Join(", ", times.Select(t => t.ToString("F1")))}; median {times.Order().ElementAt(times.Count / 2):F1}");
            await r.RerankAsync(Query, docs, null, ct);
            output.WriteLine($"GPU time of the last pass: {segments.Sum(s => s.LastGpuMs):F1} ms");
            if (Environment.GetEnvironmentVariable("SHARPLIGHT_RERANK_PROFILE") == "1")
            {
                foreach (var segment in segments)
                {
                    segment.Profile = true;
                    segment.ResetProfile();
                }

                await r.RerankAsync(Query, docs, null, ct);
                foreach (var segment in segments)
                {
                    output.WriteLine(segment.ProfileReport(40));
                }
            }
        }
    }
}
