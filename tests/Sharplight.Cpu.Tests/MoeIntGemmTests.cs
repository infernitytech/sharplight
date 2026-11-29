using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// MatMulId experts with prompt-sized item counts on the integer GEMM (#224): every such expert's items give exactly what a plain
/// MatMul of those rows on the expert's weight gives (the same <see cref="IntGemm"/> tiles), and the gate / up pair with the gated
/// activation and the weighted slot sum keep matching the separate nodes. Run under <c>SHARPLIGHT_CPU_ISA=avx512|avxvnni|avx2|v128</c> too.
/// </summary>
public class MoeIntGemmTests
{
    private const int Experts = 3;
    private const int N = 70;

    public static IEnumerable<object[]> Formats() => IntDotTests.DecoderRecords();

    /// <summary>Expert weights [Experts, N, k] from a fixture's rows, repeated along K so the rows span several K chunks.</summary>
    private static (byte[] Weights, int K, long RowBytes) ExpertWeights(GgmlDequantTests.Record record, int n = N, int shift = 0)
    {
        int reps = (int)Math.Ceiling(1100.0 / record.Cols);
        int k = record.Cols * reps;
        long srcRowBytes = record.Type.ByteSize(record.Cols);
        long rowBytes = record.Type.ByteSize(k);
        var weights = new byte[Experts * n * rowBytes];
        for (int r = 0; r < Experts * n; r++)
        {
            for (int j = 0; j < reps; j++)
            {
                int src = (r * 3 + j + shift) % record.Rows;
                Array.Copy(record.Blocks, src * srcRowBytes, weights, r * rowBytes + j * srcRowBytes, srcRowBytes);
            }
        }

        return (weights, k, rowBytes);
    }

    [Theory, MemberData(nameof(Formats))]
    public void ExpertsWithManyItemsMatchPlainMatMul(int index, string label)
    {
        Assert.SkipUnless(IntGemm.Enabled, "no integer GEMM tile on this tier");
        var record = GgmlDequantTests.Load()[index];
        var (weights, k, rowBytes) = ExpertWeights(record);
        int t = 45, s = 2;
        var x = Kit.Rand(t * k, 23, 2f);

        // Expert 0 gets every row's first slot (45 items), expert 1 most second slots, expert 2 a few (the integer dots).
        var ids = Enumerable.Range(0, t * s).Select(i => i % s == 0 ? 0 : (i / s) % 9 == 4 ? 2 : 1).ToArray();
        var tg = new TestGraph();
        var xin = tg.InF("x", TestGraph.T, k);
        var idin = tg.In("ids", DataType.I32, TestGraph.T, s);
        var w = tg.W("w", record.Type, new Shape(Experts, N, k), weights, zeroCopy: false);
        tg.B.Output("y", tg.B.Emit1("MatMulId", [xin, w, idin]));
        float[] y;
        using (var m = Kit.Compile(tg.B.Build(), maxTokens: 64, intDot: true))
        {
            Kit.Set(m, xin, x);
            Kit.Set(m, idin, ids);
            var p = Kit.P(t);
            m.Run(p);
            y = Kit.Out(m, "y", p);
        }

        for (int e = 0; e < 2; e++)
        {
            var items = Enumerable.Range(0, t * s).Where(i => ids[i] == e).ToArray();
            Assert.True(items.Length >= MatMulOp.IntGemmMinRows);
            var rows = new float[items.Length * k];
            for (int i = 0; i < items.Length; i++)
            {
                Array.Copy(x, items[i] / s * k, rows, i * k, k);
            }

            var plain = new TestGraph();
            var pin = plain.InF("x", TestGraph.T, k);
            var pw = plain.W("w", record.Type, new Shape(N, k), weights[(int)(e * N * rowBytes)..(int)((e + 1) * N * rowBytes)], zeroCopy: false);
            plain.B.Output("y", plain.B.MatMul(pin, pw));
            using var pm = Kit.Compile(plain.B.Build(), maxTokens: 64, intDot: true);
            Kit.Set(pm, pin, rows);
            var pp = Kit.P(items.Length);
            pm.Run(pp);
            var expected = Kit.Out(pm, "y", pp);
            for (int i = 0; i < items.Length; i++)
            {
                for (int j = 0; j < N; j++)
                {
                    Assert.True(expected[i * N + j] == y[items[i] * N + j],
                        $"{label} expert {e} item {items[i]} column {j}: {y[items[i] * N + j]} vs {expected[i * N + j]}");
                }
            }
        }
    }

    /// <summary>
    /// A gate / up pair with many items per expert on the integer GEMM: the fused gated activation equals the separate SiLU and Mul
    /// and -1 ids give zeros. The rows are a multiple of every tier's panel width: a unit's SiLU then splits into vectors and a tail
    /// at the same columns as the separate op's.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void GatedPairOnTheIntegerGemmMatchesSeparateNodes(bool perSlot)
    {
        Assert.SkipUnless(IntGemm.Enabled, "no integer GEMM tile on this tier");
        var record = GgmlDequantTests.Load().First(r => r.Type == DataType.Q4_K);
        const int n = 96;
        var (gateBlocks, k, _) = ExpertWeights(record, n);
        var (upBlocks, _, _) = ExpertWeights(record, n, 5);
        int t = 40, s = 3;
        var x = Kit.Rand(t * (perSlot ? s : 1) * k, 29);
        var ids = Enumerable.Range(0, t * s).Select(i => i % 7 == 3 ? -1 : (i * 5 + i / 3) % Experts).ToArray();
        float[][] Run(bool separate)
        {
            var tg = new TestGraph();
            var xin = perSlot ? tg.InF("x", TestGraph.T, s, k) : tg.InF("x", TestGraph.T, k);
            var idin = tg.In("ids", DataType.I32, TestGraph.T, s);
            var gate = tg.B.Emit1("MatMulId", [xin, tg.W("gate", record.Type, new Shape(Experts, n, k), gateBlocks, zeroCopy: false), idin]);
            var up = tg.B.Emit1("MatMulId", [xin, tg.W("up", record.Type, new Shape(Experts, n, k), upBlocks, zeroCopy: false), idin]);
            var silu = tg.B.Silu(gate);
            tg.B.Output("h", tg.B.Mul(silu, up));
            if (separate)
            {
                tg.B.Output("silu", silu);
                tg.B.Output("up", up);
            }

            using var m = Kit.Compile(tg.B.Build(), maxTokens: 64, intDot: true);
            Kit.Set(m, xin, x);
            Kit.Set(m, idin, ids);
            var p = Kit.P(t);
            m.Run(p);
            return [Kit.Out(m, "h", p)];
        }

        var fused = Run(false)[0];
        Assert.Equal(Run(true)[0], fused);
        for (int item = 0; item < t * s; item++)
        {
            if (ids[item] == -1)
            {
                Assert.Equal(new float[n], fused.AsSpan(item * n, n).ToArray());
            }
        }
    }

    /// <summary>The weighted slot sum after integer-GEMM products equals the separate Mul, Permute and ReduceSum.</summary>
    [Fact]
    public void WeightedSlotSumOnTheIntegerGemmMatchesSeparateNodes()
    {
        Assert.SkipUnless(IntGemm.Enabled, "no integer GEMM tile on this tier");
        var record = GgmlDequantTests.Load().First(r => r.Type == DataType.Q8_0);
        var (blocks, k, _) = ExpertWeights(record);
        int t = 33, s = 4;
        var x = Kit.Rand(t * s * k, 37);
        var weights = Kit.Rand(t * s, 41);
        var ids = Enumerable.Range(0, t * s).Select(i => i % 5 == 2 ? -1 : (i * 7 + i / 3) % Experts).ToArray();
        float[] Run(bool separate)
        {
            var tg = new TestGraph();
            var xin = tg.InF("x", TestGraph.T, s, k);
            var idin = tg.In("ids", DataType.I32, TestGraph.T, s);
            var win = tg.InF("w", TestGraph.T, s, 1);
            var down = tg.B.Emit1("MatMulId", [xin, tg.W("down", record.Type, new Shape(Experts, N, k), blocks, zeroCopy: false), idin]);
            var weighted = tg.B.Mul(down, win);
            tg.B.Output("y", tg.B.Emit1("ReduceSum", [tg.B.Permute(weighted, 0, 2, 1)]));
            if (separate)
            {
                tg.B.Output("weighted", weighted);
            }

            using var m = Kit.Compile(tg.B.Build(), maxTokens: 64, intDot: true);
            Kit.Set(m, xin, x);
            Kit.Set(m, idin, ids);
            Kit.Set(m, win, weights);
            var p = Kit.P(t);
            m.Run(p);
            return Kit.Out(m, "y", p);
        }

        Assert.Equal(Run(true), Run(false));
    }

    /// <summary>
    /// Benchmark (<c>SHARPLIGHT_BENCH=1</c>, #309): one MatMulId over 8 experts (<c>SHARPLIGHT_BENCH_EXPERTS</c>; 8 keep the weights
    /// in a Zen L3, so DRAM traffic of other jobs moves the numbers less) that all get exactly n items (one slot per token, granite-4.0-h-tiny
    /// shapes: gate / up K = 1536, N = 1024 and down K = 512, N = 1536), best of 31 runs per n. Run it once with
    /// <c>SHARPLIGHT_CPU_INT_GEMM_MOE_MIN_ITEMS=5</c> (every expert on the integer GEMM) and once with <c>=1000000</c> (every expert on the int-dot
    /// rows) per tier and thread count: where the two curves cross is the item threshold (<c>bench/results/s174/crossover.sh</c>).
    /// </summary>
    [Fact]
    public void ItemThreshold()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        Assert.SkipUnless(IntGemm.Enabled, "no integer GEMM tile on this tier");
        int E = int.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH_EXPERTS"), out var experts) ? experts : 8;
        int[] counts = [4, 5, 6, 7, 8, 10, 12, 16, 20, 24];
        foreach (var (typeName, k, n) in new[] { ("q8_0", 1536, 1024), ("q8_0", 512, 1536), ("q4_k", 1536, 1024), ("q4_k", 512, 1536) })
        {
            var type = DataType.Get(typeName);
            var format = Quant.FormatOf(type)!.Value;
            long rowBytes = type.ByteSize(k);
            var values = Kit.Rand(n * k, 7, 0.2f);
            var row = new byte[rowBytes * n];
            unsafe
            {
                fixed (float* src = values)
                fixed (byte* dst = row)
                {
                    Quant.Quantize(format, src, values.Length, dst);
                }
            }

            // Every expert gets the same rows (distinct copies, so each expert streams its own panel).
            var weights = new byte[E * row.LongLength];
            for (int e = 0; e < E; e++)
            {
                Array.Copy(row, 0, weights, e * row.LongLength, row.LongLength);
            }

            int maxT = E * counts[^1];
            var tg = new TestGraph();
            var xin = tg.InF("x", TestGraph.T, k);
            var idin = tg.In("ids", DataType.I32, TestGraph.T, 1);
            var w = tg.W("w", type, new Shape(E, n, k), weights, zeroCopy: false);
            tg.B.Output("y", tg.B.Emit1("MatMulId", [xin, w, idin]));
            using var m = Kit.Compile(tg.B.Build(), maxTokens: maxT, intDot: true);
            var x = Kit.Rand(maxT * k, 11, 2f);
            var line = new System.Text.StringBuilder($"{typeName} K={k} N={n}:");
            foreach (int c in counts)
            {
                int t = E * c;
                Kit.Set(m, xin, x[..(t * k)]);
                Kit.Set(m, idin, Enumerable.Range(0, t).Select(i => i % E).ToArray());
                var p = Kit.P(t);
                m.Run(p);
                double best = double.MaxValue;
                for (int r = 0; r < 31; r++)
                {
                    long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                    m.Run(p);
                    best = Math.Min(best, System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalSeconds);
                }

                line.Append($" n={c} {best * 1e6 / E:F1}");
            }

            Console.Error.WriteLine(line + " us per expert");
        }
    }
}
