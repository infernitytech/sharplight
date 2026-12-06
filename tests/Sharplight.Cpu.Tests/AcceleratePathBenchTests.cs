using System.Diagnostics;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// Small-row crossover of the Accelerate GEMM path against the NEON GEMM (#1764): one MatMul per weight shape and format, the NEON GEMM
/// (prepacked f32 weight) and Accelerate with 1 / 2 / 4 / 8 / 12 concurrent calls interleaved, best of the rounds. Run with
/// SHARPLIGHT_BENCH=1 (optionally SHARPLIGHT_BENCH_ROUNDS=n, SHARPLIGHT_BENCH_ROWS=8,16,...) on a Mac with SME.
/// </summary>
[Collection(CpuThreadsCollection.Name)]
public class AcceleratePathBenchTests
{
    [Fact]
    public void Small_row_crossover()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        Assert.SkipUnless(AppleBlas.Enabled, "Accelerate GEMM path is off on this host");
        int rounds = int.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH_ROUNDS"), out int r) ? r : 15;
        int[] rows = Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH_ROWS") is { } list
            ? list.Split(',').Select(int.Parse).ToArray()
            : [8, 12, 16, 24, 32, 48, 64, 128];
        int[] splits = [0, 1, 2, 4, 8, 12];   // 0 = NEON GEMM
        var shapes = new (string Type, int N, int K)[]
        {
            ("f32", 4096, 4096), ("f32", 3072, 768), ("f32", 768, 3072), ("f16", 4096, 4096), ("bf16", 4096, 4096), ("f16", 3072, 768),
        };
        foreach (var (type, n, k) in shapes)
        {
            var (data, _) = QuantTests.MakeWeight(type, n, k, 91);
            var x = Kit.Rand(rows.Max() * k, 92);
            var models = new CompiledModel[2];
            var inputs = new Value[2];
            for (int i = 0; i < 2; i++)
            {
                var tg = new TestGraph();
                inputs[i] = tg.InF("x", TestGraph.T, k);
                tg.B.Output("y", tg.B.MatMul(inputs[i], tg.W("w", DataType.Get(type), new Shape(n, k), data)));
                MatMulOp.AccelerateAllowed = i == 1;
                try
                {
                    models[i] = Kit.Compile(tg.B.Build(), maxTokens: rows.Max());
                }
                finally
                {
                    MatMulOp.AccelerateAllowed = true;
                }

                Kit.Set(models[i], inputs[i], x);
            }

            MatMulOp.AccelerateMinRowsOverride = 1;
            try
            {
                foreach (int m in rows)
                {
                    var p = Kit.P(m);
                    var best = new double[splits.Length];
                    Array.Fill(best, double.MaxValue);
                    for (int round = 0; round < rounds; round++)
                    {
                        for (int s = 0; s < splits.Length; s++)
                        {
                            MatMulOp.AccelerateSplitsOverride = splits[s];
                            var model = models[splits[s] == 0 ? 0 : 1];
                            model.Run(p);   // warm (prepack / f32 copy on the first)
                            long t0 = Stopwatch.GetTimestamp();
                            model.Run(p);
                            best[s] = Math.Min(best[s], Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
                        }
                    }

                    Console.Error.WriteLine($"{type} {n}x{k} rows {m}: neon {best[0]:F3} | acc " + string.Join(" / ",
                        Enumerable.Range(1, splits.Length - 1).Select(s => $"x{splits[s]} {best[s]:F3}")) + " ms");
                }
            }
            finally
            {
                MatMulOp.AccelerateMinRowsOverride = 0;
                MatMulOp.AccelerateSplitsOverride = 0;
                models[0].Dispose();
                models[1].Dispose();
            }
        }
    }
}
