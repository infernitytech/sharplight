using System.Diagnostics;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// Op-level timing of prompt attention on the tiled NEON kernel against the Accelerate path (#1887) with the default worker count and 2 / 6 / 12 threads working
/// through the tasks, interleaved, best of the rounds: ViT-B/16 and DINOv2-L shapes (batched form) and causal LLM prefills of several
/// lengths. Run with SHARPLIGHT_BENCH=1 (optionally SHARPLIGHT_BENCH_ROUNDS=n) on a Mac with SME.
/// </summary>
[Collection(CpuThreadsCollection.Name)]
public class AcceleratedAttentionBenchTests
{
    [Fact]
    public void Tiled_against_accelerate()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        Assert.SkipUnless(AppleBlas.Enabled, "Accelerate GEMM path is off on this host");
        int rounds = int.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH_ROUNDS"), out int r) ? r : 15;
        int[] calls = [-1, 0, 2, 6, 12];   // -1 = tiled, 0 = the default
        // (name, batch, rows, hq, hkv, d, causal)
        var shapes = new (string Name, int Batch, int Rows, int Hq, int Hkv, int D, bool Causal)[]
        {
            ("vit-b16 b1", 1, 197, 12, 12, 64, false), ("vit-b16 b8", 8, 197, 12, 12, 64, false), ("dinov2-l b1", 1, 257, 16, 16, 64, false),
            ("dinov2-l b8", 8, 257, 16, 16, 64, false), ("bidir 64", 1, 64, 12, 12, 64, false), ("bidir 96", 1, 96, 12, 12, 64, false),
            ("bidir 128", 1, 128, 12, 12, 64, false), ("causal 64", 1, 64, 16, 8, 128, true), ("causal 128", 1, 128, 16, 8, 128, true),
            ("causal 256", 1, 256, 16, 8, 128, true), ("causal 512", 1, 512, 16, 8, 128, true), ("causal 1024", 1, 1024, 16, 8, 128, true),
            ("causal 2048", 1, 2048, 16, 8, 128, true), ("causal 4096", 1, 4096, 16, 8, 128, true),
        };
        int minRows = AttentionOp.AccelerateMinRows;
        int callsBefore = AttentionOp.AccelerateCalls;
        try
        {
            AttentionOp.AccelerateMinRows = 1;
            foreach (var (name, batch, rows, hq, hkv, d, causal) in shapes)
            {
                int t = batch * rows;
                var q = Kit.Rand(t * hq * d, 1);
                var k = Kit.Rand(t * hkv * d, 2);
                var v = Kit.Rand(t * hkv * d, 3);
                var models = new CompiledModel[2];
                for (int i = 0; i < 2; i++)
                {
                    var tg = new TestGraph();
                    var qi = tg.InF("q", TestGraph.T, hq, d);
                    var ki = tg.InF("k", Dim.Of(t), hkv, d);
                    var vi = tg.InF("v", Dim.Of(t), hkv, d);
                    var attributes = batch > 1
                        ? Attributes.From(("scale", 0.125f), (BatchedAttention.RowsAttribute, (long)rows), (BatchedAttention.KeysAttribute, (long)rows))
                        : Attributes.From(("scale", 0.125f), ("causal", causal));
                    tg.B.Output("o", tg.B.Emit1("Attention", [qi, ki, vi], attributes));
                    AttentionOp.AccelerateAllowed = i == 1;
                    try
                    {
                        models[i] = Kit.Compile(tg.B.Build(), maxTokens: t);
                    }
                    finally
                    {
                        AttentionOp.AccelerateAllowed = true;
                    }

                    Kit.Set(models[i], qi, q);
                    Kit.Set(models[i], ki, k);
                    Kit.Set(models[i], vi, v);
                }

                var p = Kit.P(t);
                var best = new double[calls.Length];
                Array.Fill(best, double.MaxValue);
                for (int round = 0; round < rounds; round++)
                {
                    for (int c = 0; c < calls.Length; c++)
                    {
                        AttentionOp.AccelerateCalls = Math.Max(0, calls[c]);
                        var model = models[calls[c] < 0 ? 0 : 1];
                        model.Run(p);
                        long t0 = Stopwatch.GetTimestamp();
                        model.Run(p);
                        best[c] = Math.Min(best[c], Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
                    }
                }

                foreach (var model in models)
                {
                    model.Dispose();
                }

                Console.Error.WriteLine($"{name,-12} tiled {best[0]:F3} | acc " + string.Join(" / ",
                    Enumerable.Range(1, calls.Length - 1).Select(c => calls[c] == 0 ? $"auto {best[c]:F3}" : $"x{calls[c]} {best[c]:F3}")) + " ms");
            }
        }
        finally
        {
            AttentionOp.AccelerateMinRows = minRows;
            AttentionOp.AccelerateCalls = callsBefore;
        }
    }

    /// <summary>
    /// Packed batches (spans, as EncoderAdapter / multi-sequence prefill pack them) at the default thresholds: short sequences must stay as
    /// fast as the tiled kernel, long ones take Accelerate per sequence.
    /// </summary>
    [Fact]
    public void Packed_tiled_against_accelerate()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        Assert.SkipUnless(AppleBlas.Enabled, "Accelerate GEMM path is off on this host");
        int rounds = int.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH_ROUNDS"), out int r) ? r : 30;
        const int hq = 12, d = 64;
        // (total rows, sequence length, causal)
        var shapes = new (int T, int Length, bool Causal)[]
        {
            (512, 32, false), (1024, 16, false), (2048, 64, true), (512, 128, false), (2048, 256, false), (2048, 512, true), (4096, 1024, true),
        };
        foreach (var (t, length, causal) in shapes)
        {
            var q = Kit.Rand(t * hq * d, 1);
            var k = Kit.Rand(t * hq * d, 2);
            var v = Kit.Rand(t * hq * d, 3);
            var spans = new int[2 * t];
            for (int row = 0; row < t; row++)
            {
                spans[2 * row] = row / length * length;
                spans[2 * row + 1] = Math.Min(length, t - spans[2 * row]);
            }

            var models = new CompiledModel[2];
            for (int i = 0; i < 2; i++)
            {
                var tg = new TestGraph();
                var qi = tg.InF("q", TestGraph.T, hq, d);
                var ki = tg.InF("k", TestGraph.T, hq, d);
                var vi = tg.InF("v", TestGraph.T, hq, d);
                var si = tg.In("spans", DataType.I32, TestGraph.T, 2);
                tg.B.Output("o", tg.B.Emit1("Attention", [qi, ki, vi, si], Attributes.From(("scale", 0.125f), ("causal", causal))));
                AttentionOp.AccelerateAllowed = i == 1;
                try
                {
                    models[i] = Kit.Compile(tg.B.Build(), maxTokens: t);
                }
                finally
                {
                    AttentionOp.AccelerateAllowed = true;
                }

                Kit.Set(models[i], qi, q);
                Kit.Set(models[i], ki, k);
                Kit.Set(models[i], vi, v);
                Kit.Set(models[i], si, spans);
            }

            var p = Kit.P(t);
            var best = new double[2];
            Array.Fill(best, double.MaxValue);
            long passes = AttentionOp.AcceleratePasses;
            for (int round = 0; round < rounds; round++)
            {
                for (int i = 0; i < 2; i++)
                {
                    models[i].Run(p);
                    long t0 = Stopwatch.GetTimestamp();
                    models[i].Run(p);
                    best[i] = Math.Min(best[i], Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
                }
            }

            bool took = AttentionOp.AcceleratePasses > passes;
            foreach (var model in models)
            {
                model.Dispose();
            }

            Console.Error.WriteLine($"packed T {t,5} x {length,4}{(causal ? " causal" : "       ")} tiled {best[0]:F3} | default {best[1]:F3} ms"
                + $" ({(took ? "accelerate" : "tiled")})");
        }
    }
}
