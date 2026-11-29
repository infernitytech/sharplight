namespace Sharplight.Cpu.Tests;

/// <summary>
/// MatMul output epilogues (bias vector over the last axis, residual Add, activation) on the GEMM and the row paths,
/// against the unfused reference, with and without prepacked static weights.
/// </summary>
public class MatMulEpilogueTests
{
    [Theory]
    [InlineData(3)]     // float rows: epilogue pass after the product
    [InlineData(37)]    // GEMM with edge tiles: epilogue per tile
    public void BiasResidualActivation(int tokens)
    {
        const int K = 64;
        const int N = 40;
        var x = Kit.Rand(tokens * K, 41);
        var w = Kit.Rand(N * K, 42, 0.2f);
        var b = Kit.Rand(N, 43);
        var r = Kit.Rand(tokens * N, 44);
        var tg = new TestGraph();
        var xin = tg.InF("x", TestGraph.T, K);
        var rin = tg.InF("r", TestGraph.T, N);
        var wv = tg.WF("w", w, N, K);
        var bv = tg.WF("b", b, N);
        var brow = tg.WF("brow", b, 1, N);
        tg.B.Output("full", tg.B.Unary("Relu", tg.B.Add(rin, tg.B.Add(tg.B.MatMul(xin, wv), bv))));
        tg.B.Output("bias", tg.B.Add(brow, tg.B.MatMul(xin, wv)));
        tg.B.Output("act", tg.B.Unary("Tanh", tg.B.MatMul(xin, wv)));
        var shared = tg.B.MatMul(xin, wv);
        var sharedBias = tg.B.Add(shared, bv);
        tg.B.Output("shared", tg.B.Add(sharedBias, shared));   // the product feeds two nodes: nothing is fused
        using var m = Kit.Compile(tg.B.Build(), maxTokens: 64);
        Kit.Set(m, xin, x);
        Kit.Set(m, rin, r);
        var p = Kit.P(tokens);
        m.Run(p);
        m.Run(p);   // second run uses the prepacked weight
        var mm = Ref.MatMul(x, tokens, K, w, N);
        Kit.AssertClose(mm.Select((v, i) => Math.Max(0f, v + b[i % N] + r[i])).ToArray(), Kit.Out(m, "full", p), 1e-4, 1e-5, "full");
        Kit.AssertClose(mm.Select((v, i) => v + b[i % N]).ToArray(), Kit.Out(m, "bias", p), 1e-4, 1e-5, "bias");
        Kit.AssertClose(mm.Select(MathF.Tanh).ToArray(), Kit.Out(m, "act", p), 1e-4, 1e-5, "act");
        Kit.AssertClose(mm.Select((v, i) => 2 * v + b[i % N]).ToArray(), Kit.Out(m, "shared", p), 1e-4, 1e-5, "shared");
    }

    /// <summary>
    /// GEMM on prepacked weights with several L2 row blocks, panel groups, edge tiles in M and N and a partial last K block (#74):
    /// the blocked order must give the same sums as the reference, epilogue applied once after the last K block.
    /// </summary>
    [Theory]
    [InlineData(300)]
    [InlineData(127)]
    public void L2_blocked_gemm(int tokens)
    {
        const int K = 600;
        const int N = 200;
        var x = Kit.Rand(tokens * K, 45);
        var w = Kit.Rand(N * K, 46, 0.1f);
        var b = Kit.Rand(N, 47);
        var tg = new TestGraph();
        var xin = tg.InF("x", TestGraph.T, K);
        var wv = tg.WF("w", w, N, K);
        var bv = tg.WF("b", b, N);
        tg.B.Output("y", tg.B.Unary("Relu", tg.B.Add(tg.B.MatMul(xin, wv), bv)));
        using var m = Kit.Compile(tg.B.Build(), maxTokens: 320);
        Kit.Set(m, xin, x);
        var p = Kit.P(tokens);
        m.Run(p);
        var first = Kit.Out(m, "y", p);
        m.Run(p);
        var mm = Ref.MatMul(x, tokens, K, w, N);
        var expected = mm.Select((v, i) => Math.Max(0f, v + b[i % N])).ToArray();
        Kit.AssertClose(expected, first, 1e-4, 1e-5, "first run");
        Kit.AssertClose(expected, Kit.Out(m, "y", p), 1e-4, 1e-5, "second run");
    }

    /// <summary>
    /// The prepacked GEMM in K chunks (#304: operands larger than the last-level cache, here a 256 KiB cache so a small shape
    /// splits K = 600 into 256 + 256 + 88, the next chunk packed while the current one is multiplied) gives bit for bit the
    /// unchunked result.
    /// </summary>
    [Theory]
    [InlineData(300)]
    [InlineData(127)]
    public void K_chunked_gemm_is_bit_identical(int tokens)
    {
        const int K = 600;
        const int N = 200;
        var x = Kit.Rand(tokens * K, 48);
        var w = Kit.Rand(N * K, 49, 0.1f);
        var b = Kit.Rand(N, 50);
        float[] Run(long cacheBytes)
        {
            var tg = new TestGraph();
            var xin = tg.InF("x", TestGraph.T, K);
            var wv = tg.WF("w", w, N, K);
            var bv = tg.WF("b", b, N);
            tg.B.Output("y", tg.B.Unary("Relu", tg.B.Add(tg.B.MatMul(xin, wv), bv)));
            using var m = Kit.Compile(tg.B.Build(), maxTokens: 320);
            Kit.Set(m, xin, x);
            var p = Kit.P(tokens);
            MatMulOp.CacheBytesOverride = cacheBytes;
            try
            {
                m.Run(p);
                m.Run(p);
            }
            finally
            {
                MatMulOp.CacheBytesOverride = 0;
            }

            return Kit.Out(m, "y", p);
        }

        MatMulOp.CacheBytesOverride = 256 << 10;
        Assert.True(MatMulOp.GemmKChunk((tokens + Gemm.MR - 1) / Gemm.MR * Gemm.MR, (N + Gemm.NR - 1) / Gemm.NR * Gemm.NR, K) < K);
        MatMulOp.CacheBytesOverride = 1L << 40;
        Assert.Equal(K, MatMulOp.GemmKChunk(tokens, N, K));
        MatMulOp.CacheBytesOverride = 0;
        var whole = Run(1L << 40);
        var chunked = Run(256 << 10);
        Assert.Equal(whole, chunked);
        var mm = Ref.MatMul(x, tokens, K, w, N);
        Kit.AssertClose(mm.Select((v, i) => Math.Max(0f, v + b[i % N])).ToArray(), chunked, 1e-4, 1e-5, "chunked");
    }

    /// <summary>K chunks are equal multiples of the K block and cover K (#304).</summary>
    [Fact]
    public void K_chunk_sizes()
    {
        MatMulOp.CacheBytesOverride = 32L << 20;
        try
        {
            // R-CNN fc6 on a 32 MiB L3 (AVX-512 tiles): two 1000-row activation buffers and 1024 weight columns of 512 floats each fit 8 MiB.
            long chunk = MatMulOp.GemmKChunk(1000, 1024, 12544);
            Assert.Equal(0, chunk % Gemm.KC);
            Assert.True(chunk < 12544 && (2 * 1000 + 1024) * sizeof(float) * chunk <= 8L << 20);
            Assert.Equal(768, MatMulOp.GemmKChunk(1576, 3072, 768));   // vit b8: fits half the L3, one pass
        }
        finally
        {
            MatMulOp.CacheBytesOverride = 0;
        }
    }
}
