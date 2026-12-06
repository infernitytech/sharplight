namespace Sharplight.Cpu.Tests;

/// <summary>
/// The native SME int8 kernel (#1803, <see cref="SmeInt8"/>, <c>native/sharplight_cpu</c>): exact int32 sums over all of K, and the column
/// share of <see cref="DynamicInt8MatMulOp"/> on it. Skipped where the library or SME is missing (everything but Apple M4 and later with
/// the library built). In the non-parallel collection because it sets process-wide statics.
/// </summary>
[Collection(CpuThreadsCollection.Name)]
public class SmeInt8Tests
{
    /// <summary>
    /// The kernel against a scalar int32 reference: edge rows and columns, a column range starting past 0, extreme codes (-128 · -128 over
    /// K = 4096, sums up to 2^26, still exact as f32 here because they are multiples of 2^14) and nothing written outside the range.
    /// </summary>
    [Theory]
    [InlineData(1, 1, 4, 0, 1, false)]
    [InlineData(37, 70, 96, 0, 70, false)]
    [InlineData(37, 70, 96, 32, 64, false)]
    [InlineData(100, 45, 256, 32, 45, false)]
    [InlineData(17, 33, 4096, 0, 33, true)]
    public unsafe void Sums_are_exact_int32_over_all_of_k(int m, int n, int k, int n0, int n1, bool extreme)
    {
        Assert.SkipUnless(SmeInt8.Available, $"SME int8 kernel unavailable: {SmeInt8.UnavailableReason}");
        var rng = new Random(1803);
        var a = new sbyte[m * k];
        var w = new sbyte[n * k];
        for (int i = 0; i < a.Length; i++)
        {
            a[i] = extreme ? (sbyte)-128 : (sbyte)rng.Next(-128, 128);
        }

        for (int i = 0; i < w.Length; i++)
        {
            w[i] = extreme ? (sbyte)(i % 3 == 0 ? 127 : -128) : (sbyte)rng.Next(-128, 128);
        }

        var pa = new sbyte[SmeInt8.PackedBytes(m, k)];
        var pb = new sbyte[SmeInt8.PackedBytes(n, k)];
        int ldc = n + 3;
        var c = new float[(m + 1) * ldc];
        Array.Fill(c, -1.5f);
        fixed (sbyte* ap = a, wp = w, pap = pa, pbp = pb)
        {
            fixed (float* cp = c)
            {
                for (int i = 0; i < m; i++)
                {
                    SmeInt8.PackRow(ap + i * k, i, k, pap);
                }

                SmeInt8.PackB(wp, k, n, k, pbp);
                SmeInt8.Gemm(pap, m, k, pbp, n0, n1, cp, ldc);
            }
        }

        for (int i = 0; i <= m; i++)
        {
            for (int j = 0; j < ldc; j++)
            {
                float expected = -1.5f;
                if (i < m && j >= n0 && j < n1)
                {
                    int sum = 0;
                    for (int q = 0; q < k; q++)
                    {
                        sum += a[i * k + q] * w[j * k + q];
                    }

                    expected = sum;
                }

                Assert.True(c[i * ldc + j] == expected, $"c[{i}, {j}] = {c[i * ldc + j]}, expected {expected}");
            }
        }
    }

    /// <summary>
    /// A static int8 QDQ product (requantized output, bias, residual) gives the same bits with its SME share as on the integer tiles alone
    /// and as the graph without integer dots, activation codes -128 / 127 and a partial last panel included; below
    /// <see cref="DynamicInt8MatMulOp.SmeMinRows"/> rows it takes no share.
    /// </summary>
    [Theory]
    [InlineData(70, 50)]
    [InlineData(33, 40)]
    [InlineData(197, 90)]
    [InlineData(20, 50)]   // too few rows
    public void Static_int8_sme_share_equals_the_integer_tiles(int tokens, int share)
    {
        Assert.SkipUnless(SmeInt8.Available, $"SME int8 kernel unavailable: {SmeInt8.UnavailableReason}");
        Assert.SkipUnless(IntGemm.Enabled && IntGemm.ExactProducts, "exact integer GEMM off on this host");
        const int n = 203;   // partial last SME block and integer panel
        const int k = 576;   // two K chunks of the integer tiles
        var rng = new Random(52);
        var w = new float[n * k];
        for (int i = 0; i < w.Length; i++)
        {
            int code = i % k == 0 ? (i / k % 2 == 0 ? 127 : -127) : rng.Next(-127, 128);
            w[i] = code * 0.001f * (1 + i / k % 7);
        }

        var tg = new TestGraph();
        var b = tg.B;
        var xin = tg.InF("x", TestGraph.T, k);
        var rin = tg.InF("r", TestGraph.T, n);
        var dq = StaticInt8MatMulTests.Requantize(b, xin, 0.03f, "x");
        var product = StaticInt8MatMulTests.Requantize(b, b.MatMul(dq, tg.WF("w", w, n, k)), 0.1f, "y");
        b.Output("y", b.Add(b.Add(tg.WF("b", Kit.Rand(n, 53), n), product), rin));
        var graph = Optimization.FusionKit.Optimize(b.Build());
        var x = Kit.Rand(tokens * k, 54, 3f);
        x[0] = -9f;   // code -128
        x[k + 1] = 9f;   // code 127
        var r = Kit.Rand(tokens * n, 55);
        var p = Kit.P(tokens);
        (float[] Values, long Share, bool OnSme) RunGraph(bool intDot, int smeShare)
        {
            int saved = MatMulOp.IntGemmAccelerateShare;
            int savedSme = DynamicInt8MatMulOp.SmeShare;
            MatMulOp.IntGemmAccelerateShare = 0;
            DynamicInt8MatMulOp.SmeShare = smeShare;
            try
            {
                using var m = Kit.Compile(graph, maxTokens: 200, intDot: intDot);
                Kit.Set(m, graph.Inputs.Single(v => v.Name == "x"), x);
                Kit.Set(m, graph.Inputs.Single(v => v.Name == "r"), r);
                m.Run(p);
                m.Run(p);   // second run reuses the packed weight
                var op = m.Segments.OfType<CpuCompiledSegment>().Single().Ops.OfType<DynamicInt8MatMulOp>().SingleOrDefault();
                return (Kit.Out(m, "y", p), op?.ShareColumns ?? -1, op?.ShareOnSme ?? false);
            }
            finally
            {
                MatMulOp.IntGemmAccelerateShare = saved;
                DynamicInt8MatMulOp.SmeShare = savedSme;
            }
        }

        var (reference, _, _) = RunGraph(intDot: false, 0);
        var (plain, plainShare, _) = RunGraph(intDot: true, 0);
        var (sme, smeCols, onSme) = RunGraph(intDot: true, share);
        Assert.Equal(0, plainShare);
        int expected = tokens >= DynamicInt8MatMulOp.SmeMinRows ? n * share / 100 / SmeInt8.Block * SmeInt8.Block : 0;
        Assert.Equal(expected, smeCols);
        Assert.Equal(expected > 0, onSme);
        Assert.True(reference.AsSpan().SequenceEqual(plain), "integer tiles differ from the f32 GEMM of the codes");
        Assert.True(plain.AsSpan().SequenceEqual(sme), "the SME share differs from the integer tiles");
    }
}
