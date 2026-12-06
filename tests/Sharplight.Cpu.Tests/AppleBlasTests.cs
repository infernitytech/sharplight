using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// The GEMM path on Apple's Accelerate (<see cref="AppleBlas"/>, #1764; on by default on Macs with SME): f32 weights in place,
/// other formats decoded to an f32 copy once or chunk by chunk per run, the epilogue applied afterwards. Skipped where the path
/// is off (other systems, <c>SHARPLIGHT_CPU_ACCELERATE=0</c>). In the non-parallel collection because it sets
/// <see cref="MatMulOp.AccelerateChunkRowsOverride"/>, which every MatMul of the process reads.
/// </summary>
[Collection(CpuThreadsCollection.Name)]
public class AppleBlasTests
{
    public static TheoryData<string, int, int> Cases()
    {
        var data = new TheoryData<string, int, int>();
        foreach (var type in new[] { "f32", "f16", "bf16", "q8_0", "q4_0" })
        {
            foreach (int chunkRows in new[] { 0, 48 })
            {
                foreach (int tokens in new[] { 9, 37 })
                {
                    if (type != "f32" || chunkRows == 0)
                    {
                        data.Add(type, chunkRows, tokens);
                    }
                }
            }
        }

        return data;
    }

    /// <summary>
    /// y = relu(x · Wᵀ + b + r) against a double reference of the decoded weight; <paramref name="chunkRows"/> &gt; 0 decodes the
    /// weight 48 rows at a time (N = 200: four full chunks and a partial one) instead of keeping an f32 copy.
    /// </summary>
    [Theory, MemberData(nameof(Cases))]
    public void Gemm_matches_reference(string type, int chunkRows, int tokens)
    {
        Assert.SkipUnless(AppleBlas.Enabled, "Accelerate GEMM path is off on this host");
        const int N = 200;
        const int K = 256;
        var (data, deq) = QuantTests.MakeWeight(type, N, K, 61);
        var x = Kit.Rand(tokens * K, 62);
        var b = Kit.Rand(N, 63);
        var r = Kit.Rand(tokens * N, 64);
        var tg = new TestGraph();
        var xin = tg.InF("x", TestGraph.T, K);
        var rin = tg.InF("r", TestGraph.T, N);
        var w = tg.W("w", DataType.Get(type), new Shape(N, K), data);
        var bv = tg.WF("b", b, N);
        tg.B.Output("y", tg.B.Unary("Relu", tg.B.Add(rin, tg.B.Add(tg.B.MatMul(xin, w), bv))));
        MatMulOp.AccelerateChunkRowsOverride = chunkRows;
        try
        {
            using var m = Kit.Compile(tg.B.Build(), maxTokens: 64);
            Kit.Set(m, xin, x);
            Kit.Set(m, rin, r);
            var p = Kit.P(tokens);
            m.Run(p);
            var first = Kit.Out(m, "y", p);
            m.Run(p);   // the second run reuses the f32 copy (chunkRows 0, non-f32 formats)
            var expected = new float[tokens * N];
            for (int t = 0; t < tokens; t++)
            {
                for (int n = 0; n < N; n++)
                {
                    double s = 0;
                    for (int c = 0; c < K; c++)
                    {
                        s += (double)x[t * K + c] * deq[n * K + c];
                    }

                    expected[t * N + n] = Math.Max(0f, (float)s + b[n] + r[t * N + n]);
                }
            }

            Kit.AssertClose(expected, first, 1e-4, 1e-4, $"{type} first run");
            Assert.Equal(first, Kit.Out(m, "y", p));
        }
        finally
        {
            MatMulOp.AccelerateChunkRowsOverride = 0;
        }
    }

    /// <summary>
    /// A row's result does not depend on the row count of the product (observed for Accelerate on the M6, 8-1,576 rows at
    /// K = 768, N = 3072): the first 9 rows of a 197-row product equal a 9-row product bit for bit.
    /// </summary>
    [Fact]
    public void Rows_do_not_depend_on_the_row_count()
    {
        Assert.SkipUnless(AppleBlas.Enabled, "Accelerate GEMM path is off on this host");
        const int N = 384;
        const int K = 768;
        var x = Kit.Rand(197 * K, 71);
        var w = Kit.Rand(N * K, 72, 0.1f);
        var tg = new TestGraph();
        var xin = tg.InF("x", TestGraph.T, K);
        tg.B.Output("y", tg.B.MatMul(xin, tg.WF("w", w, N, K)));
        using var m = Kit.Compile(tg.B.Build(), maxTokens: 197);
        Kit.Set(m, xin, x);
        var all = Kit.P(197);
        m.Run(all);
        var many = Kit.Out(m, "y", all);
        var few = Kit.P(9);
        m.Run(few);
        Assert.Equal(many.AsSpan(0, 9 * N).ToArray(), Kit.Out(m, "y", few));
    }

    /// <summary>
    /// Accelerate gives the NEON GEMM's results bit for bit (observed on the M6: both sum each output as one in-order chain of fused
    /// multiply-adds over K), with edge tiles in M and N, K past several 256-blocks with a partial last one, f32 and f16 weights.
    /// </summary>
    [Theory]
    [InlineData("f32", 37, 600)]
    [InlineData("f32", 197, 768)]
    [InlineData("f16", 37, 600)]
    [InlineData("f16", 197, 768)]
    public void Gemm_is_bit_identical_to_the_neon_gemm(string type, int tokens, int k)
    {
        Assert.SkipUnless(AppleBlas.Enabled, "Accelerate GEMM path is off on this host");
        const int N = 200;
        var (data, _) = QuantTests.MakeWeight(type, N, k, 81);
        var x = Kit.Rand(tokens * k, 82);
        float[] Run(bool accelerate)
        {
            var tg = new TestGraph();
            var xin = tg.InF("x", TestGraph.T, k);
            tg.B.Output("y", tg.B.MatMul(xin, tg.W("w", DataType.Get(type), new Shape(N, k), data)));
            MatMulOp.AccelerateAllowed = accelerate;
            try
            {
                using var m = Kit.Compile(tg.B.Build(), maxTokens: 197);
                Kit.Set(m, xin, x);
                var p = Kit.P(tokens);
                m.Run(p);
                return Kit.Out(m, "y", p);
            }
            finally
            {
                MatMulOp.AccelerateAllowed = true;
            }
        }

        Assert.Equal(Run(false), Run(true));
    }

    /// <summary>
    /// f32 weights run the NEON GEMM below <see cref="MatMulOp.AccelerateF32MinRows"/> rows and Accelerate from it on: a row's result
    /// does not change when its product crosses the threshold (one row below, at it, well above), with the default two concurrent calls.
    /// </summary>
    [Theory]
    [InlineData(768, 300)]
    [InlineData(600, 200)]
    public void Rows_do_not_change_across_the_f32_threshold(int k, int n)
    {
        Assert.SkipUnless(AppleBlas.Enabled, "Accelerate GEMM path is off on this host");
        int below = MatMulOp.AccelerateF32MinRows - 1;
        int above = MatMulOp.AccelerateF32MinRows + 25;
        var x = Kit.Rand(above * k, 73);
        var w = Kit.Rand(n * k, 74, 0.1f);
        var tg = new TestGraph();
        var xin = tg.InF("x", TestGraph.T, k);
        tg.B.Output("y", tg.B.MatMul(xin, tg.WF("w", w, n, k)));
        using var m = Kit.Compile(tg.B.Build(), maxTokens: above);
        Kit.Set(m, xin, x);
        float[] Rows(int rows)
        {
            var p = Kit.P(rows);
            m.Run(p);
            return Kit.Out(m, "y", p);
        }

        var many = Rows(above);
        Assert.Equal(many.AsSpan(0, below * n).ToArray(), Rows(below));
        Assert.Equal(many.AsSpan(0, (below + 1) * n).ToArray(), Rows(below + 1));
        Assert.Equal(many.AsSpan(0, 8 * n).ToArray(), Rows(8));
    }
}
