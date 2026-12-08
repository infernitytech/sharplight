using System.Diagnostics;
using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// Q8_0 / Q4_0 prompt products on Apple silicon (#1795): the integer <c>sdot</c> GEMM against the Accelerate f32 path (decoded f32 copy,
/// or 8 MB row chunks per run), time (best of the rounds, interleaved) and error (relative RMS against a double product of the decoded
/// weight and the f32 activations). Run with SHARPLIGHT_BENCH=1 (optionally SHARPLIGHT_BENCH_ROUNDS=n, SHARPLIGHT_BENCH_ROWS=197,1576)
/// on a Mac with SME.
/// </summary>
[Collection(CpuThreadsCollection.Name)]
public class IntGemmAccelerateBenchTests
{
    [Fact]
    public void Integer_gemm_versus_accelerate()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        Assert.SkipUnless(AppleBlas.Enabled && IntGemm.Enabled, "Accelerate GEMM path or integer GEMM off on this host");
        int rounds = int.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH_ROUNDS"), out int r) ? r : 15;
        int[] rows = Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH_ROWS") is { } list
            ? list.Split(',').Select(int.Parse).ToArray()
            : [64, 197, 394, 1576];
        var shapes = new (string Type, int N, int K)[]
        {
            ("q8_0", 3072, 768), ("q8_0", 768, 3072), ("q8_0", 2304, 768), ("q8_0", 4096, 1024), ("q8_0", 1024, 4096), ("q4_0", 3072, 768),
        };
        // hybrid forms "share" or "share x calls", e.g. 40x2
        string[] shares = Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH_SHARES") is { } sl ? sl.Split(',') : ["30", "40", "50", "50x2"];
        string[] forms = ["int gemm", "acc copy", "acc chunks", .. shares.Select(s => $"hybrid {s}")];
        foreach (var (type, n, k) in shapes)
        {
            var (data, deq) = QuantTests.MakeWeight(type, n, k, 91);
            var x = Kit.Rand(rows.Max() * k, 92);
            var tg = new TestGraph();
            var input = tg.InF("x", TestGraph.T, k);
            tg.B.Output("y", tg.B.MatMul(input, tg.W("w", DataType.Get(type), new Shape(n, k), data)));
            using var model = Kit.Compile(tg.B.Build(), maxTokens: rows.Max(), intDot: true);
            Kit.Set(model, input, x);
            try
            {
                foreach (int m in rows)
                {
                    var p = Kit.P(m);
                    var best = new double[forms.Length];
                    var error = new double[forms.Length];
                    Array.Fill(best, double.MaxValue);
                    for (int round = 0; round < rounds; round++)
                    {
                        for (int f = 0; f < forms.Length; f++)
                        {
                            MatMulOp.AccelerateIntGemm = f is 1 or 2;
                            string[] hybrid = f >= 3 ? shares[f - 3].Split('x') : ["0"];
                            MatMulOp.IntGemmAccelerateShare = int.Parse(hybrid[0]);
                            MatMulOp.IntGemmAccelerateCalls = hybrid.Length > 1 ? int.Parse(hybrid[1]) : 1;
                            MatMulOp.AccelerateChunkRowsOverride = f == 2 ? Math.Clamp((8L << 20) / (k * 4) / 16 * 16, 16, n) : 0;
                            model.Run(p);   // warm (f32 copy on the first)
                            long t0 = Stopwatch.GetTimestamp();
                            model.Run(p);
                            best[f] = Math.Min(best[f], Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
                            if (round == 0)
                            {
                                error[f] = RelativeRms(Kit.Out(model, "y", p), x, deq, Math.Min(m, 64), n, k);
                            }
                        }
                    }

                    Console.Error.WriteLine($"{type} {n}x{k} rows {m}: " + string.Join(" | ", Enumerable.Range(0, forms.Length).Select(f =>
                        $"{forms[f]} {best[f]:F3} ({error[f]:E0})")));
                }
            }
            finally
            {
                MatMulOp.AccelerateIntGemm = false;
                MatMulOp.IntGemmAccelerateShare = 0;
                MatMulOp.IntGemmAccelerateCalls = 1;
                MatMulOp.AccelerateChunkRowsOverride = 0;
            }
        }
    }

    /// <summary>
    /// Static int8 QDQ products (#1812, <see cref="DynamicInt8MatMulOp"/>) as ViT-B/16 / DINOv2-L run them (requantized output, bias, then GELU
    /// for fc1 or a residual for the output projection): integer tiles alone vs with the Accelerate share of
    /// <c>SHARPLIGHT_BENCH_SHARES</c> (default 30, 40, 50) and, where the native SME int8 kernel is available (#1803), with the SME share of
    /// <c>SHARPLIGHT_BENCH_SME_SHARES</c> (default 40, 50, 60, 70), best of the rounds, interleaved, ms.
    /// </summary>
    [Fact]
    public void Static_int8_products_beside_accelerate()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        Assert.SkipUnless(AppleBlas.Enabled && IntGemm.Enabled && IntGemm.ExactProducts, "Accelerate GEMM path or exact integer GEMM off on this host");
        int rounds = int.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH_ROUNDS"), out int r) ? r : 15;
        int[] rows = Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH_ROWS") is { } list ? list.Split(',').Select(int.Parse).ToArray() : [197, 1576];
        int[] accShares = Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH_SHARES") is { } sl ? sl.Split(',').Select(int.Parse).ToArray() : [30, 40, 50];
        int[] smeShares = !SmeInt8.Available ? []
            : Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH_SME_SHARES") is { } ss ? ss.Split(',').Select(int.Parse).ToArray() : [40, 50, 60, 70];
        (int Acc, int Sme, string Label)[] forms = [(0, 0, "int"), .. accShares.Select(a => (a, 0, $"acc {a}")), .. smeShares.Select(e => (0, e, $"sme {e}"))];
        var shapes = new (int N, int K, string Tail)[] { (3072, 768, "gelu"), (2304, 768, ""), (768, 768, "residual"), (4096, 1024, "gelu"), (1024, 4096, "residual") };
        int saved = MatMulOp.IntGemmAccelerateShare;
        int savedSmall = DynamicInt8MatMulOp.SmallRowsShare;
        int savedSme = DynamicInt8MatMulOp.NativeShare;
        DynamicInt8MatMulOp.SmallRowsShare = 100;   // the listed share at every row count
        try
        {
            foreach (var (n, k, tail) in shapes)
            {
                var rng = new Random(95);
                var w = new float[n * k];
                for (int i = 0; i < w.Length; i++)
                {
                    w[i] = rng.Next(-127, 128) * 0.001f;
                }

                var tg = new TestGraph();
                var b = tg.B;
                var xin = tg.InF("x", TestGraph.T, k);
                var rin = tg.InF("r", TestGraph.T, n);
                var y = b.Add(tg.WF("b", Kit.Rand(n, 96), n),
                    StaticInt8MatMulTests.Requantize(b, b.MatMul(StaticInt8MatMulTests.Requantize(b, xin, 0.03f, "x"), tg.WF("w", w, n, k)), 0.1f, "y"));
                b.Output("y", tail == "gelu" ? b.Unary("Gelu", y) : tail == "residual" ? b.Add(y, rin) : y);
                var graph = Optimization.FusionKit.Optimize(b.Build());
                using var model = Kit.Compile(graph, maxTokens: rows.Max(), intDot: true);
                Kit.Set(model, graph.Inputs.Single(v => v.Name == "x"), Kit.Rand(rows.Max() * k, 97, 3f));
                Kit.Set(model, graph.Inputs.Single(v => v.Name == "r"), Kit.Rand(rows.Max() * n, 98));
                foreach (int m in rows)
                {
                    var p = Kit.P(m);
                    var best = new double[forms.Length];
                    Array.Fill(best, double.MaxValue);
                    for (int round = 0; round < rounds; round++)
                    {
                        for (int f = 0; f < forms.Length; f++)
                        {
                            MatMulOp.IntGemmAccelerateShare = forms[f].Acc;
                            DynamicInt8MatMulOp.NativeShare = forms[f].Sme;
                            model.Run(p);   // warm (f32 copy on the first)
                            long t0 = Stopwatch.GetTimestamp();
                            model.Run(p);
                            best[f] = Math.Min(best[f], Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
                        }
                    }

                    Console.Error.WriteLine($"static int8 {n}x{k} {tail} rows {m}: " + string.Join(" | ", Enumerable.Range(0, forms.Length).Select(f => $"{forms[f].Label} {best[f]:F3}")));
                }
            }
        }
        finally
        {
            MatMulOp.IntGemmAccelerateShare = saved;
            DynamicInt8MatMulOp.SmallRowsShare = savedSmall;
            DynamicInt8MatMulOp.NativeShare = savedSme;
        }
    }

    /// <summary>RMS of (y - exact) over RMS of exact for the first <paramref name="rows"/> rows.</summary>
    private static double RelativeRms(float[] y, float[] x, float[] w, int rows, int n, int k)
    {
        double e2 = 0;
        double s2 = 0;
        for (int t = 0; t < rows; t++)
        {
            for (int j = 0; j < n; j++)
            {
                double s = 0;
                for (int c = 0; c < k; c++)
                {
                    s += (double)x[t * k + c] * w[(long)j * k + c];
                }

                double d = y[t * n + j] - s;
                e2 += d * d;
                s2 += s * s;
            }
        }

        return Math.Sqrt(e2 / s2);
    }
}
