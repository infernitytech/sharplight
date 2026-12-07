using System.Diagnostics;

namespace Sharplight.Embeddings.Tests;

public sealed class RerankLatencyTests(ITestOutputHelper output)
{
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
        var (model, r) = TestHost.Load<ITextReranker>(path, dev);
        using (model)
        using (r)
        {
            var c = (TextRerankerClient)r;
            var seqs = docs.Select(d => c.Encode("which river flows through the volcano region?", d)).ToList();
            output.WriteLine($"pairs {seqs.Count}, tokens {seqs.Sum(s => s.Tokens.Length)}, max {seqs.Max(s => s.Tokens.Length)}, batch tokens {c.Runner.MaxBatchTokens}, batch seqs {c.Runner.MaxBatchSequences}");
            for (int i = 0; i < 8; i++)
            {
                var sw = Stopwatch.StartNew();
                await r.RerankAsync("which river flows through the volcano region?", docs, null, TestContext.Current.CancellationToken);
                output.WriteLine($"rerank {sw.Elapsed.TotalMilliseconds:F1} ms");
            }

            for (int i = 0; i < 4; i++)
            {
                var sw = Stopwatch.StartNew();
                var enc = docs.Select(d => c.Encode("which river flows through the volcano region?", d)).ToList();
                double te = sw.Elapsed.TotalMilliseconds;
                c.Runner.Run(enc);
                double tr = sw.Elapsed.TotalMilliseconds - te;
                var first = enc.Take(27).ToList();
                var sw1 = Stopwatch.StartNew();
                var one = c.Runner.Run(first);
                double t1 = sw1.Elapsed.TotalMilliseconds;
                var dest = new float[c.Runner.OutputLength(first)];
                sw1.Restart();
                c.Runner.Run(first, dest);
                output.WriteLine($"one pass wall {t1:F1} ms (span {sw1.Elapsed.TotalMilliseconds:F1} ms), width {c.Runner.OutputWidth}");
                output.WriteLine($"encode {te:F1} ms, run {tr:F1} ms, segments {c.Runner.Compiled.Segments.Count}, last pass gpu {string.Join(",", c.Runner.Compiled.Segments.OfType<Runtime.IProfiledSegment>().Select(g => g.LastGpuMs.ToString("F1")))} ms");
            }

            if (Environment.GetEnvironmentVariable("SHARPLIGHT_RERANK_PROFILE") == "1")
            {
                var segs = c.Runner.Compiled.Segments.OfType<Runtime.IProfiledSegment>().ToList();
                foreach (var seg in segs)
                {
                    seg.Profile = true;
                    seg.ResetProfile();
                }

                await r.RerankAsync("which river flows through the volcano region?", docs, null, TestContext.Current.CancellationToken);
                foreach (var seg in segs)
                {
                    output.WriteLine(seg.ProfileReport(40));
                }
            }
        }
    }
}
