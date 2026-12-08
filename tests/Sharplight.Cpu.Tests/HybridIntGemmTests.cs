using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// Integer GEMM beside Accelerate (#1795, <c>MatMulOp.Hybrid.cs</c>; on by default on Macs with SME from 64 rows): the first
/// <see cref="MatMulOp.IntGemmAccelerateShare"/> percent of the columns come from Accelerate on a decoded f32 copy, the rest from the
/// integer tiles, bit for bit as without the share. Static int8 QDQ products (#1812, <see cref="DynamicInt8MatMulOp"/>) take the same
/// share from f32 copies of their integer codes, whose columns stay bit-equal to the integer tiles'. Skipped where the Accelerate path or
/// the integer GEMM is off. In the non-parallel collection because it sets process-wide MatMul statics.
/// </summary>
[Collection(CpuThreadsCollection.Name)]
public class HybridIntGemmTests
{
    private const int N = 203;   // partial last integer panel
    private const int K = 256;

    /// <summary>
    /// y = relu(x · Wᵀ + b + r): the Accelerate columns match a double reference of the decoded weight and the f32 activations closely,
    /// the integer columns equal the integer GEMM's output without the share, and repeated runs give the same bits.
    /// </summary>
    [Theory]
    [InlineData("q8_0", 70, 40)]
    [InlineData("q8_0", 130, 25)]
    [InlineData("q4_0", 70, 40)]
    [InlineData("q4_k", 97, 50)]
    public void Share_columns_are_f32_and_the_rest_the_integer_gemm(string type, int tokens, int share)
    {
        Assert.SkipUnless(AppleBlas.Enabled && IntGemm.Enabled, "Accelerate GEMM path or integer GEMM off on this host");
        int k = type == "q4_k" ? 512 : K;
        var (data, deq) = QuantTests.MakeWeight(type, N, k, 31);
        var x = Kit.Rand(tokens * k, 32);
        var b = Kit.Rand(N, 33);
        var r = Kit.Rand(tokens * N, 34);
        var plain = Run(type, data, x, b, r, tokens, k, share: 0);
        var hybrid = Run(type, data, x, b, r, tokens, k, share);
        long cols = N * share / 100 / IntGemm.NR * IntGemm.NR;
        Assert.True(cols > 0);
        for (int t = 0; t < tokens; t++)
        {
            for (int n = 0; n < N; n++)
            {
                int i = t * N + n;
                if (n >= cols)
                {
                    Assert.Equal(plain[i], hybrid[i]);
                    continue;
                }

                double s = 0;
                for (int c = 0; c < k; c++)
                {
                    s += (double)x[t * k + c] * deq[n * k + c];
                }

                float expected = Math.Max(0f, (float)s + b[n] + r[i]);
                Assert.True(Math.Abs(expected - hybrid[i]) <= 1e-4 + 1e-4 * Math.Abs(expected), $"row {t} col {n}: {hybrid[i]} vs {expected}");
            }
        }
    }

    /// <summary>Below <see cref="MatMulOp.IntGemmAccelerateMinRows"/> rows, and when the copy budget is used up, the product is the integer GEMM's.</summary>
    [Theory]
    [InlineData(40, 0)]     // too few rows
    [InlineData(70, 1)]     // budget of 0 bytes
    public void Falls_back_to_the_integer_gemm(int tokens, int noBudget)
    {
        Assert.SkipUnless(AppleBlas.Enabled && IntGemm.Enabled, "Accelerate GEMM path or integer GEMM off on this host");
        var (data, _) = QuantTests.MakeWeight("q8_0", N, K, 41);
        var x = Kit.Rand(tokens * K, 42);
        var b = Kit.Rand(N, 43);
        var r = Kit.Rand(tokens * N, 44);
        var plain = Run("q8_0", data, x, b, r, tokens, K, share: 0);
        long budget = MatMulOp.IntGemmAccelerateMemoryBytes;
        MatMulOp.IntGemmAccelerateMemoryBytes = noBudget == 1 ? 0 : budget;
        try
        {
            Assert.Equal(plain, Run("q8_0", data, x, b, r, tokens, K, share: 40));
        }
        finally
        {
            MatMulOp.IntGemmAccelerateMemoryBytes = budget;
        }
    }

    /// <summary>
    /// A static int8 QDQ product (requantized output, bias, residual; <see cref="DynamicInt8MatMulOp"/>) gives the same bits with the
    /// Accelerate share as without it and as the graph without integer dots (the f32 GEMM of the codes), activation codes -128 and 127
    /// and a partial last panel included; below the minimum rows it takes no share. Below <see cref="DynamicInt8MatMulOp.SmallRowsBelow"/>
    /// rows it takes at most <paramref name="smallRowsShare"/> percent (a prefix of the full share's copy).
    /// </summary>
    [Theory]
    [InlineData(70, 40, 30)]    // the default: 30 % below 1,024 rows
    [InlineData(130, 25, 30)]
    [InlineData(97, 90, 100)]   // the full 90 %
    [InlineData(40, 40, 30)]    // too few rows
    public void Static_int8_share_columns_equal_the_integer_tiles(int tokens, int share, int smallRowsShare)
    {
        Assert.SkipUnless(AppleBlas.Enabled && IntGemm.Enabled && IntGemm.ExactProducts, "Accelerate GEMM path or exact integer GEMM off on this host");
        const int k = 576;   // two K chunks
        const float s = 0.03f;
        var rng = new Random(51);
        var w = new float[N * k];
        for (int i = 0; i < w.Length; i++)
        {
            int code = i % k == 0 ? (i / k % 2 == 0 ? 127 : -127) : rng.Next(-127, 128);
            w[i] = code * 0.001f * (1 + i / k % 7);
        }

        var tg = new TestGraph();
        var b = tg.B;
        var xin = tg.InF("x", TestGraph.T, k);
        var rin = tg.InF("r", TestGraph.T, N);
        var dq = StaticInt8MatMulTests.Requantize(b, xin, s, "x");
        var product = StaticInt8MatMulTests.Requantize(b, b.MatMul(dq, tg.WF("w", w, N, k)), 0.1f, "y");
        b.Output("y", b.Add(b.Add(tg.WF("b", Kit.Rand(N, 52), N), product), rin));
        var graph = Optimization.FusionKit.Optimize(b.Build());
        var x = Kit.Rand(tokens * k, 53, 3f);
        x[0] = -9f;   // code -128
        x[k + 1] = 9f;   // code 127
        var r = Kit.Rand(tokens * N, 54);
        var p = Kit.P(tokens);
        (float[] Values, long Share) RunGraph(bool intDot, int s)
        {
            int saved = MatMulOp.IntGemmAccelerateShare;
            int savedSmall = DynamicInt8MatMulOp.SmallRowsShare;
            int savedSme = DynamicInt8MatMulOp.NativeShare;
            MatMulOp.IntGemmAccelerateShare = s;
            DynamicInt8MatMulOp.SmallRowsShare = smallRowsShare;
            DynamicInt8MatMulOp.NativeShare = 0;   // the Accelerate form (NativeInt8ShareTests covers the native one)
            try
            {
                using var m = Kit.Compile(graph, maxTokens: 160, intDot: intDot);
                Kit.Set(m, graph.Inputs.Single(v => v.Name == "x"), x);
                Kit.Set(m, graph.Inputs.Single(v => v.Name == "r"), r);
                m.Run(p);
                var op = m.Segments.OfType<CpuCompiledSegment>().Single().Ops.OfType<DynamicInt8MatMulOp>().SingleOrDefault();
                return (Kit.Out(m, "y", p), op?.ShareColumns ?? -1);
            }
            finally
            {
                MatMulOp.IntGemmAccelerateShare = saved;
                DynamicInt8MatMulOp.SmallRowsShare = savedSmall;
                DynamicInt8MatMulOp.NativeShare = savedSme;
            }
        }

        var (reference, _) = RunGraph(intDot: false, 0);
        var (plain, plainShare) = RunGraph(intDot: true, 0);
        var (hybrid, hybridShare) = RunGraph(intDot: true, share);
        Assert.Equal(0, plainShare);
        int expectedShare = tokens >= MatMulOp.IntGemmAccelerateMinRows ? N * Math.Min(share, smallRowsShare) / 100 / IntGemm.NR * IntGemm.NR : 0;
        Assert.Equal(expectedShare, hybridShare);   // below SmallRowsBelow rows: at most SmallRowsShare percent, a prefix of the copy
        Assert.True(reference.AsSpan().SequenceEqual(plain), "integer tiles differ from the f32 GEMM of the codes");
        Assert.True(plain.AsSpan().SequenceEqual(hybrid), "the Accelerate share differs from the integer tiles");
    }

    private static float[] Run(string type, byte[] data, float[] x, float[] b, float[] r, int tokens, int k, int share)
    {
        int saved = MatMulOp.IntGemmAccelerateShare;
        MatMulOp.IntGemmAccelerateShare = share;
        try
        {
            var tg = new TestGraph();
            var xin = tg.InF("x", TestGraph.T, k);
            var rin = tg.InF("r", TestGraph.T, N);
            var w = tg.W("w", DataType.Get(type), new Shape(N, k), data);
            tg.B.Output("y", tg.B.Unary("Relu", tg.B.Add(rin, tg.B.Add(tg.B.MatMul(xin, w), tg.WF("b", b, N)))));
            using var m = Kit.Compile(tg.B.Build(), maxTokens: 160, intDot: true);
            Kit.Set(m, xin, x);
            Kit.Set(m, rin, r);
            var p = Kit.P(tokens);
            m.Run(p);
            var first = Kit.Out(m, "y", p);
            m.Run(p);
            Assert.Equal(first, Kit.Out(m, "y", p));
            return first;
        }
        finally
        {
            MatMulOp.IntGemmAccelerateShare = saved;
        }
    }
}
