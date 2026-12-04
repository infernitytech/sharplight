using System.Diagnostics;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>Throughput measurements; run with SHARPLIGHT_BENCH=1 (results go to stderr and $SHARPLIGHT_BENCH_OUT if set).</summary>
[Collection(CpuThreadsCollection.Name)]
public class BenchTests
{
    private static void Report(string s)
    {
        Console.Error.WriteLine(s);
        if (Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH_OUT") is { Length: > 0 } f)
        {
            File.AppendAllText(f, s + Environment.NewLine);
        }
    }

    private static byte[] RandomBlocks(DataType t, long rows, long k, int seed)
    {
        var rng = new Random(seed);
        var data = new byte[rows * t.ByteSize(k)];
        rng.NextBytes(data);
        int bb = t.BlockBytes;
        long nb = data.Length / bb;
        for (long b = 0; b < nb; b++)
        {
            BitConverter.TryWriteBytes(data.AsSpan((int)(b * bb), 2), (Half)(0.01f + 0.01f * (b % 5)));
        }

        if (t.BlockSize == 256)
        {
            for (long b = 0; b < nb; b++) { if (t == DataType.Q6_K)
                {
                    BitConverter.TryWriteBytes(data.AsSpan((int)(b * bb + 208), 2), (Half)0.02f);
                }
                else
                {
                    BitConverter.TryWriteBytes(data.AsSpan((int)(b * bb + 2), 2), (Half)0.01f);
                }
            }
        }

        return data;
    }

    [Theory]
    [InlineData("q8_0", 1), InlineData("q4_0", 1), InlineData("q4_k", 1), InlineData("q5_k", 1), InlineData("q6_k", 1), InlineData("f16", 1)]
    [InlineData("q8_0", 4), InlineData("q4_k", 4), InlineData("q8_0", 16), InlineData("q4_k", 16), InlineData("q8_0", 32), InlineData("q4_k", 32), InlineData("q6_k", 32), InlineData("q8_0", 128), InlineData("q4_k", 128), InlineData("q6_k", 128)]
    [InlineData("f32", 128), InlineData("q8_0", 512), InlineData("q4_k", 512)]
    [InlineData("q8_0", 1, 1024, 1024), InlineData("q8_0", 1, 3072, 1024), InlineData("q4_k", 1, 3072, 1024)]
    [InlineData("f32", 197, 3072, 768), InlineData("f32", 197, 768, 3072), InlineData("f32", 197, 2304, 768), InlineData("f32", 1576, 3072, 768)]
    [InlineData("f32", 1000, 1024, 12544)]
    [InlineData("f16", 1, 5632, 2048), InlineData("f16", 1, 2048, 5632), InlineData("f16", 1, 2048, 2048)]
    public void MatMulThroughput(string type, int tokens, int N = 17408, int K = 5120)
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        if (int.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_THREADS"), out var thr))
        {
            CpuParallel.Threads = thr;
        }

        if (Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH_K") is { Length: > 0 } onlyK && onlyK != K.ToString(System.Globalization.CultureInfo.InvariantCulture))
        {
            return;   // SHARPLIGHT_BENCH_K=<K> runs only the cases of that inner dimension
        }

        var dt = DataType.Get(type);
        var data = type == "f16" ? new byte[(long)N * K * 2] : type == "f32" ? new byte[(long)N * K * 4] : RandomBlocks(dt, N, K, 1);
        if (type == "f32")
        {
            Kit.Rand(N * K, 1).AsSpan().CopyTo(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(data.AsSpan()));
        }
        if (type == "f16") { new Random(1).NextBytes(data); for (long i = 1; i < data.Length; i += 2)
            {
                data[i] &= 0x3B;
            }
        }
        var tg = new TestGraph();
        var w = tg.W("w", dt, new Shape(N, K), data);
        var x = tg.InF("x", TestGraph.T, K);
        tg.B.Output("y", tg.B.MatMul(x, w));
        // SHARPLIGHT_BENCH_INTDOT=0 measures the f32 matrix-vector path instead of the integer-dot one.
        bool intDot = Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH_INTDOT") != "0";
        using var m = Kit.Compile(tg.B.Build(), maxTokens: tokens, intDot: intDot);
        Kit.Set(m, x, Kit.Rand(tokens * K, 2));
        var p = Kit.P(tokens);
        for (int i = 0; i < 5; i++)
        {
            m.Run(p);
        }

        int iters = tokens <= 16 ? (N * (long)K < 1 << 24 ? 3000 : 300) : 2.0 * tokens * N * K < 1e10 ? 300 : 10;
        var times = new double[iters];
        for (int i = 0; i < iters; i++)
        {
            long t0 = Stopwatch.GetTimestamp();
            m.Run(p);
            times[i] = Stopwatch.GetElapsedTime(t0).TotalSeconds;
        }
        Array.Sort(times);
        double sec = times[Math.Max(0, iters / 10)]; // 10th percentile: robust against other processes sharing the machine
        double gbps = data.Length / sec / 1e9;
        double gflops = 2.0 * tokens * N * K / sec / 1e9;
        Report($"MatMul {type,-5} {N}x{K} T={tokens,-4} {sec * 1e3,8:F3} ms  weights {data.Length / 1e6:F1} MB  {gbps,7:F1} GB/s  {gflops,8:F1} GFLOP/s  (p10 of {iters} runs, threads {CpuParallel.Threads}, {CpuIsa.Name(CpuIsa.Level)}{(intDot ? "" : ", no int-dot")})");
    }
    /// <summary>
    /// One decode token through a routed-expert layer on the CPU (gate and up products, SiLU, the down product, the weighted slot sum) with new random experts every run, so
    /// the selected experts come from memory: Qwen3-Coder-Next's shape (512 experts of 512 x 2048, top 10, Q4_K gate / up, Q6_K down) by default.
    /// </summary>
    [Theory]
    [InlineData(512, 512, 2048, 10, "q4_k", "q6_k")]
    [InlineData(512, 512, 2048, 10, "q4_k", "q4_k")]
    public void ExpertLayerThroughput(int experts, int n, int k, int slots, string upType, string downType)
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        if (int.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_THREADS"), out var thr))
        {
            CpuParallel.Threads = thr;
        }

        var up = DataType.Get(upType);
        var down = DataType.Get(downType);
        var tg = new TestGraph();
        var x = tg.InF("x", TestGraph.T, k);
        var ids = tg.In("ids", DataType.I32, TestGraph.T, slots);
        var gate = tg.B.Emit1("MatMulId", [x, tg.W("gate", up, new Shape(experts, n, k), RandomBlocks(up, (long)experts * n, k, 1)), ids]);
        var upProduct = tg.B.Emit1("MatMulId", [x, tg.W("up", up, new Shape(experts, n, k), RandomBlocks(up, (long)experts * n, k, 2)), ids]);
        var hidden = tg.B.Mul(tg.B.Silu(gate), upProduct);
        var slotWeights = tg.InF("w", TestGraph.T, slots, 1);
        var downProduct = tg.B.Emit1("MatMulId", [hidden, tg.W("down", down, new Shape(experts, k, n), RandomBlocks(down, (long)experts * k, n, 3)), ids]);
        tg.B.Output("y", tg.B.Emit1("ReduceSum", [tg.B.Permute(tg.B.Mul(downProduct, slotWeights), 0, 2, 1)]));
        using var m = Kit.Compile(tg.B.Build(), maxTokens: 1, intDot: true);
        Kit.Set(m, x, Kit.Rand(k, 4));
        Kit.Set(m, slotWeights, Kit.Rand(slots, 6));
        var p = Kit.P(1);
        var rng = new Random(5);
        const int Iters = 400;
        var times = new double[Iters];
        for (int i = -20; i < Iters; i++)
        {
            Kit.Set(m, ids, [.. Enumerable.Range(0, experts).OrderBy(_ => rng.Next()).Take(slots)]);
            long t0 = Stopwatch.GetTimestamp();
            m.Run(p);
            if (i >= 0)
            {
                times[i] = Stopwatch.GetElapsedTime(t0).TotalSeconds;
            }
        }

        Array.Sort(times);
        double bytes = slots * (2.0 * up.ByteSize((long)n * k) + down.ByteSize((long)k * n));
        Report($"ExpertLayer E={experts} {n}x{k} top {slots} {upType}/{downType}: p10 {times[Iters / 10] * 1e3:F3} ms, median {times[Iters / 2] * 1e3:F3} ms, "
            + $"{bytes / 1e6:F1} MB = {bytes / times[Iters / 10] / 1e9:F1} GB/s at p10 (threads {CpuParallel.Threads}, {CpuIsa.Name(CpuIsa.Level)})");
    }

    /// <summary>Single-thread time of the fused integer dots per 32 values, on 2 MB of weight rows (cache-resident) and one activation row.</summary>
    [Theory]
    [InlineData("q4_k", 2048), InlineData("q4_k", 512), InlineData("q6_k", 2048), InlineData("q6_k", 512)]
    public unsafe void FusedDotThroughput(string type, int k)
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        var dt = DataType.Get(type);
        var format = Quant.FormatOf(dt)!.Value;
        long rowBytes = dt.ByteSize(k);
        int rows = (int)((2 << 20) / rowBytes);
        var weights = RandomBlocks(dt, rows, k, 1);
        var x = Kit.Rand(k, 2);
        var activation = new byte[IntDot.RowBytes(k) + 64];
        float sink = 0;
        double best = double.MaxValue;
        double bestPairs = double.MaxValue;
        fixed (byte* w = weights, a = activation)
        fixed (float* px = x)
        {
            var row = IntDot.RowAt((byte*)(((nint)a + 63) & ~(nint)63), k);
            IntDot.Quantize(px, k, row);
            for (int round = 0; round < 50; round++)
            {
                long t0 = Stopwatch.GetTimestamp();
                for (int r = 0; r < rows; r++)
                {
                    sink += IntDot.FusedDot(format, w + r * rowBytes, row, k);
                }

                best = Math.Min(best, Stopwatch.GetElapsedTime(t0).TotalSeconds);
            }

            for (int round = 0; IntDot.HasFusedDot2(format) && round < 50; round++)
            {
                long t0 = Stopwatch.GetTimestamp();
                for (int r = 0; r + 1 < rows; r += 2)
                {
                    IntDot.FusedDot2(format, w + r * rowBytes, w + (r + 1) * rowBytes, row, k, out float first, out float second);
                    sink += first + second;
                }

                bestPairs = Math.Min(bestPairs, Stopwatch.GetElapsedTime(t0).TotalSeconds);
            }
        }

        Report($"FusedDot {type} k={k}: {best * 1e9 / ((double)rows * k / 32):F3} ns per 32 values, {bestPairs * 1e9 / ((double)rows * k / 32):F3} in row pairs ({rows} rows, sum {sink:G3})");
    }

    /// <summary>Single-thread time of unary kernels over 8192 values (L1-resident).</summary>
    [Theory]
    [InlineData("Silu"), InlineData("Tanh"), InlineData("Softplus"), InlineData("Mish"), InlineData("Erf"), InlineData("Gelu")]
    public unsafe void UnaryKernelThroughput(string op)
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        const int Count = 8192;
        var kind = Enum.Parse<UnaryKind>(op);
        var x = Kit.Rand(Count, 3, 6f);
        var y = new float[Count];
        double best = double.MaxValue;
        fixed (float* px = x, py = y)
        {
            for (int round = 0; round < 200; round++)
            {
                long t0 = Stopwatch.GetTimestamp();
                ScalarMath.Unary(kind, px, py, Count, 1, 0);
                best = Math.Min(best, Stopwatch.GetElapsedTime(t0).TotalSeconds);
            }
        }

        Report($"Unary {op}: {best * 1e6:F1} us per {Count} values");
    }

    /// <summary>
    /// Single-thread time of the GEMM epilogue's SiLU (<see cref="UnaryVectorLoops.SiluRows"/>) on 4-row tiles of <paramref name="cols"/>
    /// columns at a row stride of 3072 (Qwen3-0.6B's gate projection), as the integer GEMM applies it after storing each tile (#376).
    /// </summary>
    [Theory]
    [InlineData(8), InlineData(16), InlineData(32)]
    public unsafe void SiluTileThroughput(int cols)
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        const int Ld = 3072;
        const int Rows = 4;
        const int Width = 3072;
        var y = Kit.Rand(Rows * Ld, 3, 6f);
        double best = double.MaxValue;
        fixed (float* py = y)
        {
            for (int round = 0; round < 2000; round++)
            {
                long t0 = Stopwatch.GetTimestamp();
                for (int n0 = 0; n0 < Width; n0 += cols)
                {
                    UnaryVectorLoops.SiluRows(py + n0, Ld, Rows, cols);
                }

                best = Math.Min(best, Stopwatch.GetElapsedTime(t0).TotalSeconds);
            }
        }

        Report($"SiluRows 4x{cols} tiles: {best * 1e9 / (Rows * Width):F3} ns per value");
    }

    /// <summary>
    /// Cached attention (f16 cache) after <paramref name="past"/> tokens: Qwen3-0.6B's shape (16 query heads, 8 KV heads, head
    /// size 128) and Qwen2.5-0.5B's (14 / 2 / 64, #303).
    /// </summary>
    [Theory]
    [InlineData(1, 512, 16, 8, 128), InlineData(1, 4096, 16, 8, 128), InlineData(512, 0, 16, 8, 128), InlineData(512, 0, 14, 2, 64)]
    [InlineData(24, 0, 16, 8, 128), InlineData(32, 0, 16, 8, 128), InlineData(64, 0, 16, 8, 128), InlineData(128, 0, 16, 8, 128), InlineData(64, 0, 14, 2, 64), InlineData(128, 0, 14, 2, 64)]
    public void AttentionThroughput(int tokens, int past, int hq, int hkv, int d)
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        int ctx = past + tokens;
        var tg = new TestGraph();
        var T = TestGraph.T;
        var qi = tg.InF("q", T, hq, d);
        var kc = tg.State("kc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), hkv, d);
        var vc = tg.State("vc", DataType.F16, StateKind.ValueCache, Dim.Sym("ctx"), hkv, d);
        tg.B.Output("o", tg.B.CachedAttention(qi, kc, vc, 1f / MathF.Sqrt(d)));
        using var m = Kit.Compile(tg.B.Build(), maxTokens: tokens, ctx: ctx);
        Kit.Set(m, qi, Kit.Rand(tokens * hq * d, 1));
        var p = Kit.P(tokens, past);
        for (int i = 0; i < 5; i++)
        {
            m.Run(p);
        }

        int iters = tokens == 1 ? 2000 : tokens < 512 ? 200 : 20;
        var times = new double[iters];
        for (int i = 0; i < iters; i++)
        {
            long t0 = Stopwatch.GetTimestamp();
            m.Run(p);
            times[i] = Stopwatch.GetElapsedTime(t0).TotalSeconds;
        }

        Array.Sort(times);
        double sec = times[Math.Max(0, iters / 10)];
        double keys = tokens == 1 ? past + 1 : (tokens + 1) / 2.0;
        double gflops = 4.0 * tokens * hq * d * keys / sec / 1e9;
        Report($"Attention T={tokens,-4} past={past,-5} heads={hq}/{hkv}x{d,-3} {sec * 1e6,9:F1} us  {gflops,8:F1} GFLOP/s  (p10 of {iters} runs, threads {CpuParallel.Threads}, {CpuIsa.Name(CpuIsa.Level)})");
    }

    /// <summary>
    /// Decode attention as the model runs it (#369): <paramref name="layers"/> independent f16 caches of
    /// max(4096, <paramref name="past"/> + 1) rows (Qwen3-0.6B: 28 layers, 16 / 8 heads x 128, a 4096-row cache), one op per layer, so the K / V
    /// rows of all layers together exceed the last-level cache as they do between the weights of a decode step; reported per op.
    /// </summary>
    [Theory]
    [InlineData(512, 1), InlineData(512, 28), InlineData(576, 28), InlineData(4096, 28)]
    public void AttentionThroughputLayers(int past, int layers)
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        const int Hq = 16;
        const int Hkv = 8;
        const int D = 128;
        long ctx = Math.Max(4096, past + 1);
        var tg = new TestGraph();
        var T = TestGraph.T;
        var qi = tg.InF("q", T, Hq, D);
        for (int l = 0; l < layers; l++)
        {
            var kc = tg.State($"kc{l}", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
            var vc = tg.State($"vc{l}", DataType.F16, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
            tg.B.Output($"o{l}", tg.B.CachedAttention(qi, kc, vc, 1f / MathF.Sqrt(D)));
        }

        using var m = Kit.Compile(tg.B.Build(), maxTokens: 1, ctx: ctx);
        Kit.Set(m, qi, Kit.Rand(Hq * D, 1));
        var p = Kit.P(1, past);
        for (int i = 0; i < 5; i++)
        {
            m.Run(p);
        }

        int iters = Math.Max(20, 2000 / layers);
        var times = new double[iters];
        for (int i = 0; i < iters; i++)
        {
            long t0 = Stopwatch.GetTimestamp();
            m.Run(p);
            times[i] = Stopwatch.GetElapsedTime(t0).TotalSeconds / layers;
        }

        Array.Sort(times);
        double sec = times[Math.Max(0, iters / 10)];
        double mib = 2.0 * (past + 1) * Hkv * D * sizeof(ushort) / (1 << 20);
        Report($"Attention T=1 past={past,-5} layers={layers,-3} 16/8x128 {sec * 1e6,9:F1} us per op  {mib / 1024 / sec,6:F1} GiB/s K+V  (p10 of {iters} runs, threads {CpuParallel.Threads}, {CpuIsa.Name(CpuIsa.Level)})");
    }

    /// <summary>Bidirectional encoder attention over f32 Q/K/V: whisper-tiny (1500 rows, 6 heads) and ViT-B (197 rows, 12 heads).</summary>
    [Theory]
    [InlineData(1500, 6, 64), InlineData(197, 12, 64)]
    public void EncoderAttentionThroughput(int rows, int heads, int d)
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        var tg = new TestGraph();
        var qi = tg.InF("q", TestGraph.T, heads, d);
        var ki = tg.InF("k", TestGraph.T, heads, d);
        var vi = tg.InF("v", TestGraph.T, heads, d);
        tg.B.Output("o", tg.B.Emit1("Attention", [qi, ki, vi], Attributes.From(("scale", 1f / MathF.Sqrt(d)))));
        using var m = Kit.Compile(tg.B.Build(), maxTokens: rows);
        Kit.Set(m, qi, Kit.Rand(rows * heads * d, 1));
        Kit.Set(m, ki, Kit.Rand(rows * heads * d, 2));
        Kit.Set(m, vi, Kit.Rand(rows * heads * d, 3));
        var p = Kit.P(rows);
        for (int i = 0; i < 5; i++)
        {
            m.Run(p);
        }

        const int Iters = 50;
        var times = new double[Iters];
        for (int i = 0; i < Iters; i++)
        {
            long t0 = Stopwatch.GetTimestamp();
            m.Run(p);
            times[i] = Stopwatch.GetElapsedTime(t0).TotalSeconds;
        }

        Array.Sort(times);
        double sec = times[Iters / 10];
        double gflops = 4.0 * rows * rows * heads * d / sec / 1e9;
        Report($"EncoderAttention rows={rows,-5} heads={heads,-3} {sec * 1e6,9:F1} us  {gflops,8:F1} GFLOP/s  (p10 of {Iters} runs, threads {CpuParallel.Threads}, {CpuIsa.Name(CpuIsa.Level)})");
    }

    /// <summary>Encoder attention over equal packed sequences (i32 spans), as embedding models batch texts: <paramref name="sequences"/> of <paramref name="length"/> rows.</summary>
    [Theory]
    [InlineData(64, 16), InlineData(32, 32), InlineData(16, 64), InlineData(8, 128), InlineData(4, 256), InlineData(14, 75), InlineData(9, 113), InlineData(5, 203)]
    public void PackedAttentionThroughput(int sequences, int length)
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        const int Heads = 12;
        const int D = 64;
        int rows = sequences * length;
        var tg = new TestGraph();
        var qi = tg.InF("q", TestGraph.T, Heads, D);
        var ki = tg.InF("k", TestGraph.T, Heads, D);
        var vi = tg.InF("v", TestGraph.T, Heads, D);
        var si = tg.In("spans", DataType.I32, TestGraph.T, 2);
        tg.B.Output("o", tg.B.Emit1("Attention", [qi, ki, vi, si], Attributes.From(("scale", 1f / MathF.Sqrt(D)))));
        using var m = Kit.Compile(tg.B.Build(), maxTokens: rows);
        Kit.Set(m, qi, Kit.Rand(rows * Heads * D, 1));
        Kit.Set(m, ki, Kit.Rand(rows * Heads * D, 2));
        Kit.Set(m, vi, Kit.Rand(rows * Heads * D, 3));
        var spans = new int[2 * rows];
        for (int i = 0; i < rows; i++)
        {
            spans[2 * i] = i / length * length;
            spans[2 * i + 1] = length;
        }

        Kit.Set(m, si, spans);
        var p = Kit.P(rows);
        const int Iters = 100;
        var times = new double[Iters];
        for (int i = 0; i < Iters; i++)
        {
            long t0 = Stopwatch.GetTimestamp();
            m.Run(p);
            times[i] = Stopwatch.GetElapsedTime(t0).TotalSeconds;
        }

        Array.Sort(times);
        double sec = times[Iters / 10];
        double gflops = 4.0 * rows * length * Heads * D / sec / 1e9;
        Report($"PackedAttention rows={rows} sequences={sequences}x{length} {sec * 1e6,9:F1} us  {gflops,8:F1} GFLOP/s  (p10 of {Iters} runs, threads {CpuParallel.Threads}, {CpuIsa.Name(CpuIsa.Level)})");
    }

    /// <summary>
    /// Channels-last pooling on its own (<see cref="ChannelsLastPoolOp"/> on a [1, H, W, C] buffer): ResNet-50's stem max pool,
    /// YOLO's SPPF 5x5 stride-1 max pool, a 3x3 stride-1 average pool and the global means before classifier heads.
    /// </summary>
    [Theory]
    [InlineData("max", 64, 112, 112, 3, 2, 1), InlineData("max", 128, 20, 20, 5, 1, 2), InlineData("avg", 64, 56, 56, 3, 1, 1)]
    [InlineData("global", 2048, 7, 7, 0, 0, 0), InlineData("global", 1280, 7, 7, 0, 0, 0), InlineData("global", 256, 56, 56, 0, 0, 0)]
    public unsafe void PoolThroughput(string mode, int c, int h, int w, int k, int s, int pad)
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        if (int.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_THREADS"), out var thr))
        {
            CpuParallel.Threads = thr;
        }

        bool global = mode == "global";
        int ho = global ? 1 : (h + 2 * pad - k) / s + 1;
        int wo = global ? 1 : (w + 2 * pad - k) / s + 1;
        var x = NewRef([1, c, h, w], ChannelsLast.Strides([1, c, h, w]));
        var y = global ? NewRef([1, c], [c, 1]) : NewRef([1, c, ho, wo], ChannelsLast.Strides([1, c, ho, wo]));
        var data = Kit.Rand(c * h * w, 1);
        data.AsSpan().CopyTo(new Span<float>(x.P, data.Length));
        CpuOp op = global ? ChannelsLastPoolOp.Global(x, y, false) : new ChannelsLastPoolOp(x, y, mode == "max", [k, k], [s, s], [pad, pad, pad, pad], [1, 1], false);
        var p = new Runtime.RunParameters();
        for (int i = 0; i < 20; i++)
        {
            op.Run(p);
        }

        const int Iters = 500;
        var times = new double[Iters];
        for (int i = 0; i < Iters; i++)
        {
            long t0 = Stopwatch.GetTimestamp();
            op.Run(p);
            times[i] = Stopwatch.GetElapsedTime(t0).TotalSeconds;
        }

        Array.Sort(times);
        double sec = times[Iters / 10];
        double gbps = 4.0 * ((long)c * h * w + (long)c * ho * wo) / sec / 1e9;
        Report($"Pool {mode,-6} c={c,-4} {h}x{w} k{k} s{s} p{pad} {sec * 1e6,8:F1} us  {gbps,6:F1} GB/s  (p10 of {Iters} runs, threads {CpuParallel.Threads}, {CpuIsa.Name(CpuIsa.Level)})");
        System.Runtime.InteropServices.NativeMemory.AlignedFree(x.Buf.Ptr);
        System.Runtime.InteropServices.NativeMemory.AlignedFree(y.Buf.Ptr);
    }

    private static unsafe TRef NewRef(long[] dims, long[] strides)
    {
        long n = 1;
        foreach (var d in dims)
        {
            n *= d;
        }

        var buf = new Buf { Bytes = n * 4, Ptr = (byte*)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)(n * 4), 64) };
        return new TRef { Type = DataType.F32, Dims = dims, Strides = strides, Buf = buf, P = buf.Ptr };
    }
}
