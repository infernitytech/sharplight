using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Graph patterns the Vulkan lowerer fuses into single kernels (checked against the unfused CPU reference):
/// elementwise + row norm, norm + elementwise, dual matvec + elementwise epilogue, L2Norm inside the delta rule,
/// RmsNorm + rope (+ cache write).
/// </summary>
public sealed class FusionTests
{
    [Theory]
    [InlineData(1, 64)]
    [InlineData(5, 100)]
    [InlineData(3, 5120)]
    public void ResidualAddThenRmsNorm(int t, int d)
    {
        Gpu.Require();
        var tg = new TG();
        var x = tg.InF("x", TG.T, d);
        var r = tg.InF("r", TG.T, d);
        var h = tg.B.Add(x, r);
        tg.B.Output("h", h);                                       // group output still materialized
        tg.B.Output("n", tg.B.RmsNorm(h, tg.RandW("w", DataType.F32, 1f, d), 1e-6f));
        tg.B.Output("l2", tg.B.L2Norm(tg.B.Mul(x, x), 1e-6f));   // group feeding L2Norm, intermediate not materialized
        Diff.Check("Fusion.add+norm", tg.B.Build(), new Step(t, 0, (x, Rnd.F((long)t * d, 1)), (r, Rnd.F((long)t * d, 2))), atol: 2e-5, rtol: 1e-4, what: $"T={t} D={d}");
    }

    /// <summary>
    /// A post-norm, the residual add and the next pre-norm (Gemma's per-layer pattern) in one launch: the head norm reduced in a first
    /// pass, the group and the tail norm as before; rows short enough to stay in registers and rows the passes reload.
    /// </summary>
    [Theory]
    [InlineData(1, 64, true)]
    [InlineData(5, 100, false)]
    [InlineData(3, 5376, true)]
    [InlineData(2, 40000, true)]
    public void NormThenResidualAddThenNorm(int t, int d, bool headWeight)
    {
        Gpu.Require();
        var tg = new TG();
        var x = tg.InF("x", TG.T, d);
        var r = tg.InF("r", TG.T, d);
        var post = headWeight ? tg.B.RmsNorm(x, tg.RandW("wh", DataType.F32, 1f, d), 1e-6f) : tg.B.RmsNorm(x, null, 1e-5f);
        var h = tg.B.Add(r, post);
        tg.B.Output("h", h);
        tg.B.Output("n", tg.B.RmsNorm(h, tg.RandW("w", DataType.F32, 1f, d), 1e-6f));
        Diff.Check("Fusion.norm+add+norm", tg.B.Build(), new Step(t, 0, (x, Rnd.F((long)t * d, 1)), (r, Rnd.F((long)t * d, 2))), atol: 3e-5, rtol: 2e-4,
            what: $"T={t} D={d} weight={headWeight}");
    }

    [Theory]
    [InlineData(1, 4, 128)]
    [InlineData(6, 3, 32)]
    [InlineData(2, 2, 300)]
    public void GatedRmsNorm(int t, int h, int d)
    {
        Gpu.Require();
        var tg = new TG();
        var o = tg.InF("o", TG.T, h, d);
        var z = tg.InF("z", TG.T, h * d);
        var n = tg.B.RmsNorm(o, tg.RandW("w", DataType.F32, 1f, d), 1e-6f);
        tg.B.Output("y", tg.B.Mul(n, tg.B.Silu(tg.B.Reshape(z, 0, h, d))));
        Diff.Check("Fusion.norm+gate", tg.B.Build(), new Step(t, 0, (o, Rnd.F((long)t * h * d, 1)), (z, Rnd.F((long)t * h * d, 2))), atol: 2e-5, rtol: 1e-4, what: $"T={t}");
    }

    public static IEnumerable<object[]> DualCases()
    {
        foreach (var fmt in new[] { "f32", "bf16", "f16", "f8e4m3_b128", "q8_0", "q4_k" })
        {
            foreach (var t in new[] { 1, 3, 8, 9, 16, 20, 70, 140 })
            {
                yield return [fmt, t];
            }
        }
    }

    [Theory]
    [MemberData(nameof(DualCases))]
    public void SwiGluDualMatvec(string fmt, int t)
    {
        Gpu.Require();
        int K = 1024, N = 96;                                      // K >= 1024: split-K decode kernel
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var g = tg.B.MatMul(x, tg.RandW("wg", DataType.Get(fmt), 0.1f, N, K));
        var u = tg.B.MatMul(x, tg.RandW("wu", DataType.Get(fmt), 0.1f, N, K));
        tg.B.Output("y", tg.B.Mul(tg.B.Silu(g), u));
        // Small K variant goes through the one-subgroup-per-row matvec.
        var x2 = tg.InF("x2", TG.T, 256);
        var g2 = tg.B.MatMul(x2, tg.RandW("wg2", DataType.Get(fmt), 0.1f, 40, 256));
        var u2 = tg.B.MatMul(x2, tg.RandW("wu2", DataType.Get(fmt), 0.1f, 40, 256));
        tg.B.Output("y2", tg.B.Mul(g2, tg.B.Sigmoid(u2)));
        // From 2 rows on tensor-core products with f16 activations (~1 % error; the skinny GEMM for 2-16 rows of formats without
        // an integer-dot matvec, gemm_cm2 above). For q8_0 / q4_k the integer-dot matvec quantizes the activations to
        // 8 bits, an absolute error proportional to the weight row norms (large: random K-quant rows carry big offsets), which
        // silu(g) * u multiplies by the other factor.
        bool intDot = fmt is "q8_0" or "q4_k";
        double atol = intDot ? 6e-1 : t > 1 ? 1e-1 : 2e-3, rtol = intDot || t > 1 ? 1e-2 : 1e-3;
        // 17-64 rows of fp8 weights: the dual fp8 GEMM (E4M3 activations, one 64-row tile); 70 and 140 rows: the separate GEMMs.
        Diff.Check("Fusion.dual." + fmt, tg.B.Build(), new Step(t, 0, (x, Rnd.F((long)t * K, 3)), (x2, Rnd.F((long)t * 256, 4))), atol: atol, rtol: rtol,
            maxTokens: Math.Max(64, t), what: $"T={t}");
    }

    /// <summary>
    /// Elementwise groups after matmuls of int-dot weights run in the matvec's store at decode sizes: a sigmoid gate, a gate with
    /// two row vectors (softplus(x + bias) * a, the linear-attention decay), a residual add of a tensor; other row counts run the
    /// matmul and the group's own launch.
    /// </summary>
    [Theory]
    [InlineData("q4_k", 1)]
    [InlineData("q4_k", 3)]
    [InlineData("q4_k", 8)]
    [InlineData("q4_k", 9)]
    [InlineData("q6_k", 2)]
    [InlineData("iq4_xs", 1)]
    [InlineData("iq4_xs", 4)]
    [InlineData("q8_0", 12)]
    [InlineData("q8_0", 40)]
    public void IntDotMatvecEpilogue(string fmt, int t)
    {
        Gpu.Require();
        int K = 1024;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var r = tg.InF("r", TG.T, 256);
        tg.B.Output("beta", tg.B.Sigmoid(tg.B.MatMul(x, tg.RandW("wb", DataType.Get(fmt), 0.1f, 32, K))));
        var alpha = tg.B.MatMul(x, tg.RandW("wa", DataType.Get(fmt), 0.1f, 32, K));
        tg.B.Output("g", tg.B.Mul(tg.B.Softplus(tg.B.Add(alpha, tg.RandW("dt", DataType.F32, 1f, 32))), tg.RandW("a", DataType.F32, 1f, 32)));
        tg.B.Output("res", tg.B.Add(tg.B.MatMul(x, tg.RandW("wr", DataType.Get(fmt), 0.1f, 256, K)), r));
        Diff.Check("Fusion.intdot-epi." + fmt, tg.B.Build(), new Step(t, 0, (x, Rnd.F((long)t * K, 11)), (r, Rnd.F((long)t * 256, 12))),
            atol: 6e-1, rtol: 1e-2, maxTokens: 64, what: $"T={t}");
    }

    /// <summary>
    /// Row norms read by integer-dot matvecs: at decode sizes the norm writes their q8_1 rows (a residual Add + RmsNorm read by two
    /// projections; a per-head RmsNorm gated by SiLU, read as [T, heads * D] by a third), larger steps of the q8_0 range quantize into
    /// the same rows, larger ones take the other kernels.
    /// </summary>
    [Theory]
    [InlineData("q4_k", 1)]
    [InlineData("q4_k", 5)]
    [InlineData("q4_k", 8)]
    [InlineData("q4_k", 9)]
    [InlineData("q8_0", 2)]
    [InlineData("q8_0", 12)]
    [InlineData("q8_0", 16)]
    public void NormQuantizedForIntDot(string fmt, int t)
    {
        Gpu.Require();
        int K = 1024, heads = 8, d = 128;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var r = tg.InF("r", TG.T, K);
        var h = tg.B.RmsNorm(tg.B.Add(x, r), tg.RandW("wn", DataType.F32, 1f, K), 1e-6f);
        tg.B.Output("a", tg.B.MatMul(h, tg.RandW("wa", DataType.Get(fmt), 0.1f, 256, K)));
        tg.B.Output("b", tg.B.MatMul(h, tg.RandW("wb", DataType.Get(fmt), 0.1f, 64, K)));
        var o = tg.InF("o", TG.T, heads, d);
        var z = tg.InF("z", TG.T, heads * d);
        var gated = tg.B.Mul(tg.B.RmsNorm(o, tg.RandW("wo", DataType.F32, 1f, d), 1e-6f), tg.B.Silu(tg.B.Reshape(z, 0, heads, d)));
        tg.B.Output("c", tg.B.MatMul(tg.B.Reshape(gated, 0, heads * d), tg.RandW("wc", DataType.Get(fmt), 0.1f, 128, heads * d)));
        Diff.Check("Fusion.normq8." + fmt, tg.B.Build(),
            new Step(t, 0, (x, Rnd.F((long)t * K, 7)), (r, Rnd.F((long)t * K, 8)), (o, Rnd.F((long)t * K, 9)), (z, Rnd.F((long)t * K, 10))),
            atol: 6e-1, rtol: 1e-2, maxTokens: 32, what: $"T={t}");
    }

    /// <summary>
    /// Matmul + bias row (q / k / v / o projections with biases): single rows add the bias in the split-K matvec's store, row counts
    /// whose f16 tensor-core GEMM splits K add it in the split-K reduction, from 1024 rows the hand-written f16 GEMM (CUDA) adds it in its
    /// store, other row counts run the matmul and the Add; a bias
    /// added to a matmul output that is also read elsewhere is not folded.
    /// </summary>
    [Theory]
    [InlineData("bf16", 20)]
    [InlineData("bf16", 171)]
    [InlineData("f16", 300)]
    [InlineData("bf16", 1100)]
    [InlineData("mxfp4", 100)]
    [InlineData("f32", 1)]
    [InlineData("f16", 1)]
    [InlineData("q8_0", 1)]
    [InlineData("q4_k", 1)]
    [InlineData("f8e4m3_b128", 1)]
    [InlineData("f16", 3)]
    [InlineData("q8_0", 20)]
    public void MatMulBias(string fmt, int t)
    {
        Gpu.Require();
        int K = 1024, N = 160;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var q = tg.B.Add(tg.B.MatMul(x, tg.RandW("wq", DataType.Get(fmt), 0.1f, N, K)), tg.RandW("bq", DataType.F32, 0.5f, N));
        var k = tg.B.Add(tg.RandW("bk", DataType.F32, 0.5f, 64), tg.B.MatMul(x, tg.RandW("wk", DataType.Get(fmt), 0.1f, 64, K)));
        var shared = tg.B.MatMul(x, tg.RandW("wv", DataType.Get(fmt), 0.1f, 64, K));
        tg.B.Output("q", tg.B.Silu(q));
        tg.B.Output("k", k);
        tg.B.Output("v", tg.B.Add(shared, tg.RandW("bv", DataType.F32, 0.5f, 64)));
        tg.B.Output("raw", shared);
        bool intDot = fmt is "q8_0" or "q4_k";
        double atol = intDot ? 6e-1 : t > 1 ? 1e-1 : 2e-3, rtol = intDot || t > 1 ? 1e-2 : 1e-3;
        Diff.Check("Fusion.bias." + fmt, tg.B.Build(), new Step(t, 0, (x, Rnd.F((long)t * K, 5))), atol: atol, rtol: rtol,
            maxTokens: Math.Max(32, t), what: $"T={t}");
    }

    /// <summary>
    /// Sibling projections with biases at prompt sizes: on Vulkan one unsplit gemm_cm2 over the concatenated weights (its grid fills a
    /// wave of tiles) that adds the biases in its store, with a partial last row tile and a last member that is no multiple of the column tile.
    /// </summary>
    [Theory]
    [InlineData("bf16", 2048, true)]
    [InlineData("bf16", 2001, true)]
    [InlineData("f16", 2001, true)]
    [InlineData("q8_0", 2001, true)]
    [InlineData("bf16", 2001, false)]
    public void SiblingProjectionsPrompt(string fmt, int t, bool bias)
    {
        Gpu.Require();
        const int K = 256;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var xn = tg.B.RmsNorm(tg.B.Add(x, x), null, 1e-6f);   // the fused norm writes an f16 copy without row scales
        foreach (var (name, n) in new[] { ("q", 1536), ("k", 512), ("v", 300) })
        {
            var y = tg.B.MatMul(xn, tg.RandW("w" + name, DataType.Get(fmt), 0.1f, n, K));
            tg.B.Output(name, bias ? tg.B.Add(y, tg.RandW("b" + name, DataType.F32, 0.5f, n)) : y);
        }

        Diff.Check("Fusion.siblings-prompt." + fmt, tg.B.Build(), new Step(t, 0, (x, Rnd.F((long)t * K, 5))), atol: fmt == "q8_0" ? 6e-1 : 1e-1, rtol: 1e-2,
            maxTokens: t, what: $"T={t} bias={bias}");
    }

    /// <summary>
    /// Sibling projections reading the same rows (q / k / v, with or without biases): at the batches where each one splits K, one
    /// multi-output GEMM over the concatenated weight rows reduces into every output in its last workgroups (the last width, 136,
    /// is not a multiple of the column tile); other batches run each projection on its own (skinny GEMM, split-K or plain GEMM).
    /// </summary>
    [Theory]
    [InlineData("bf16", 16, true)]
    [InlineData("bf16", 40, true)]
    [InlineData("bf16", 64, true)]
    [InlineData("bf16", 200, true)]
    [InlineData("bf16", 300, true)]
    [InlineData("bf16", 448, true)]
    [InlineData("f16", 100, false)]
    [InlineData("f16", 300, false)]
    [InlineData("q8_0", 64, false)]
    [InlineData("f8e4m3_b128", 40, false)]
    [InlineData("f8e4m3_b128", 64, true)]
    public void SiblingProjections(string fmt, int t, bool bias)
    {
        Gpu.Require();
        int K = 1536;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var xn = tg.B.Mul(x, x);
        foreach (var (name, n) in new[] { ("q", 1024L), ("k", 256L), ("v", 136L) })
        {
            var y = tg.B.MatMul(xn, tg.RandW("w" + name, DataType.Get(fmt), 0.1f, n, K));
            tg.B.Output(name, bias ? tg.B.Add(y, tg.RandW("b" + name, DataType.F32, 0.5f, n)) : y);
        }

        double atol = fmt == "f8e4m3_b128" ? 1.5 : 1e-1, rtol = fmt == "f8e4m3_b128" ? 5e-2 : 1e-2;
        Diff.Check("Fusion.siblings." + fmt, tg.B.Build(), new Step(t, 0, (x, Rnd.F((long)t * K, 6))), atol: atol, rtol: rtol,
            maxTokens: Math.Max(64, t), what: $"T={t} bias={bias}");
    }

    [Theory]
    [InlineData(2, 4, 32, 16)]
    [InlineData(1, 2, 128, 128)]
    public void L2NormedQkInDeltaRule(int Hk, int Hv, int Dk, int Dv)
    {
        Gpu.Require();
        var tg = new TG();
        var T = TG.T;
        var qkv = tg.InF("qkv", T, 2 * Hk * Dk + Hv * Dv);         // one strided buffer, as after the causal conv
        var q = tg.B.L2Norm(tg.B.Reshape(tg.B.Slice(qkv, 1, 0, Hk * Dk), 0, Hk, Dk), 1e-6f);
        var k = tg.B.L2Norm(tg.B.Reshape(tg.B.Slice(qkv, 1, Hk * Dk, Hk * Dk), 0, Hk, Dk), 1e-6f);
        var v = tg.B.Reshape(tg.B.Slice(qkv, 1, 2 * Hk * Dk, Hv * Dv), 0, Hv, Dv);
        var gi = tg.InF("g", T, Hv);
        var bi = tg.InF("b", T, Hv);
        var st = tg.State("ssm", DataType.F32, StateKind.Recurrent, Hv, Dv, Dk);
        tg.B.Output("o", tg.B.Emit("GatedDeltaRule", [q, k, v, gi, bi, st], Attributes.From(("scale", 1f / MathF.Sqrt(Dk))), writes: [st])[0]);
        int C = 2 * Hk * Dk + Hv * Dv;
        int[] chunks = [3, 1, 2, 1];
        var steps = chunks.Select((c, i) => new Step(c, 0, (qkv, Rnd.F(c * C, 1 + i)),
            (gi, Rnd.F(c * Hv, 31 + i).Select(x => -Math.Abs(x)).ToArray()), (bi, Rnd.F(c * Hv, 41 + i).Select(Math.Abs).ToArray()))).ToList();
        Diff.Check("Fusion.l2+delta", tg.B.Build(), steps, atol: 2e-4, rtol: 2e-3, maxTokens: 8, what: $"Hk={Hk} Hv={Hv} Dk={Dk} Dv={Dv}");
    }

    /// <summary>
    /// Grouped value heads (Qwen3-Next): q and k heads repeated in place (Reshape, Tile, Reshape) before the delta rule, which reads key
    /// head h / repeats instead (with and without the L2 norms absorbed too), over decode rows and a prefill chunk of the chunked form.
    /// </summary>
    [Theory]
    [InlineData(2, 4, 32, 16, true)]
    [InlineData(2, 6, 64, 32, false)]
    [InlineData(4, 8, 128, 128, true)]
    public void RepeatedKeyHeadsInDeltaRule(int Hk, int Hv, int Dk, int Dv, bool norm)
    {
        Gpu.Require();
        var tg = new TG();
        var T = TG.T;
        int repeats = Hv / Hk;
        var qkv = tg.InF("qkv", T, 2 * Hk * Dk + Hv * Dv);
        Value Heads(int offset)
        {
            var heads = tg.B.Reshape(tg.B.Slice(qkv, 1, offset, Hk * Dk), 0, Hk, Dk);
            heads = norm ? tg.B.L2Norm(heads, 1e-6f) : tg.B.Scale(heads, 0.05f);
            var tiled = tg.B.Emit1("Tile", [tg.B.Reshape(heads, 0, Hk, 1, Dk)], Attributes.From(("repeats", new long[] { 1, 1, repeats, 1 })));
            return tg.B.Reshape(tiled, 0, (long)Hv, Dk);
        }

        var q = Heads(0);
        var k = Heads(Hk * Dk);
        var v = tg.B.Reshape(tg.B.Slice(qkv, 1, 2 * Hk * Dk, Hv * Dv), 0, Hv, Dv);
        var gi = tg.InF("g", T, Hv);
        var bi = tg.InF("b", T, Hv);
        var st = tg.State("ssm", DataType.F32, StateKind.Recurrent, Hv, Dv, Dk);
        tg.B.Output("o", tg.B.Emit("GatedDeltaRule", [q, k, v, gi, bi, st], Attributes.From(("scale", 1f / MathF.Sqrt(Dk))), writes: [st])[0]);
        int C = 2 * Hk * Dk + Hv * Dv;
        int[] chunks = [3, 1, 80, 1];
        var steps = chunks.Select((c, i) => new Step(c, 0, (qkv, Rnd.F(c * C, 1 + i)),
            (gi, Rnd.F(c * Hv, 31 + i).Select(x => -Math.Abs(x)).ToArray()), (bi, Rnd.F(c * Hv, 41 + i).Select(Math.Abs).ToArray()))).ToList();
        Diff.Check("Fusion.repeat+delta", tg.B.Build(), steps, atol: 2e-4, rtol: 2e-3, maxTokens: 128, what: $"Hk={Hk} Hv={Hv} Dk={Dk} Dv={Dv} norm={norm}");
    }

    [Theory]
    [InlineData("f16", 16, 16, true)]
    [InlineData("f32", 32, 32, true)]
    [InlineData("f16", 256, 64, true)]
    [InlineData("f16", 128, 128, false)]
    [InlineData("f32", 64, 32, false)]
    public void NormRopeIntoCache(string cacheType, int D, int rot, bool norm)
    {
        Gpu.Require();
        int Hq = 4;
        int Hkv = 2;
        int ctx = 32;
        var tg = new TG();
        var T = TG.T;
        var qf = tg.InF("qf", T, Hq, 2 * D);                       // q and gate interleaved per head (strided q)
        var q = tg.B.Slice(qf, 2, 0, D);
        var ki = tg.InF("k", T, Hkv * D);
        var vi = tg.InF("v", T, Hkv, D);
        var pos = tg.In("pos", DataType.I32, T, 4);
        var rope = Attributes.From(("dims", rot), ("base", 10000f), ("style", "neox"), ("interleaved", true)).With("sections", new[] { rot / 8, rot / 8, rot / 4, 0 });
        var kh = tg.B.Reshape(ki, 0, Hkv, D);
        q = tg.B.Emit1("Rope", [norm ? tg.B.RmsNorm(q, tg.RandW("qn", DataType.F32, 1f, D), 1e-6f) : q, pos], rope);
        var k = tg.B.Emit1("Rope", [norm ? tg.B.RmsNorm(kh, tg.RandW("kn", DataType.F32, 1f, D), 1e-6f) : kh, pos], rope);
        var ct = DataType.Get(cacheType);
        var kc = tg.State("kc", ct, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", ct, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        tg.B.CacheWrite(kc, k); tg.B.CacheWrite(vc, vi);
        tg.B.Output("o", tg.B.CachedAttention(q, kc, vc, 1f / MathF.Sqrt(D)));
        int[] chunks = [5, 1, 3, 1];
        int past = 0;
        var steps = new List<Step>();
        foreach (var (c, i) in chunks.Select((c, i) => (c, i)))
        {
            var p = Enumerable.Range(0, c * 4).Select(j => past + j / 4).ToArray();
            steps.Add(new Step(c, past, (qf, Rnd.F(c * Hq * 2 * D, 10 + i)), (ki, Rnd.F(c * Hkv * D, 20 + i)), (vi, Rnd.F(c * Hkv * D, 30 + i)), (pos, p)));
            past += c;
        }
        Diff.Check("Fusion.norm+rope+cache", tg.B.Build(), steps, atol: 3e-4, rtol: 2e-3, maxTokens: 8, ctx: ctx, what: $"{cacheType} D={D} norm={norm}");
    }

    /// <summary>
    /// A weight-less RmsNorm of the value rows (Gemma 4's v_norm) before the value cache write, next to q / k norms: on CUDA the merged
    /// <c>rope_qkv</c> launch normalizes the value rows itself (#2349, <c>NORM_V</c>), so the step has no RmsNorm launch of its own; the
    /// attention output matches the CPU in both the 64-thread and the warp form's caches (f16 / f32 / f8e4m3_b32).
    /// </summary>
    [Theory]
    [InlineData("f16", 256)]
    [InlineData("f32", 64)]
    [InlineData("f8e4m3_b32", 128)]
    public void ValueNormInRopeQkv(string cacheType, int D)
    {
        Gpu.Require();
        int Hq = 4;
        int Hkv = 2;
        int ctx = 128;
        var tg = new TG();
        var T = TG.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var vi = tg.InF("v", T, Hkv, D);
        var pos = tg.In("pos", DataType.I32, T, 1);
        var rope = Attributes.From(("dims", D), ("base", 10000f), ("style", "neox"));
        var q = tg.B.Emit1("Rope", [tg.B.RmsNorm(qi, tg.RandW("qn", DataType.F32, 1f, D), 1e-6f), pos], rope);
        var k = tg.B.Emit1("Rope", [tg.B.RmsNorm(ki, tg.RandW("kn", DataType.F32, 1f, D), 1e-6f), pos], rope);
        var ct = DataType.Get(cacheType);
        var kc = tg.State("kc", ct, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", ct, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        tg.B.CacheWrite(kc, k);
        tg.B.CacheWrite(vc, tg.B.RmsNorm(vi, null, 1e-6f));
        tg.B.Output("o", tg.B.CachedAttention(q, kc, vc, 1f / MathF.Sqrt(D)));
        int[] chunks = [5, 1, 70, 3, 1];
        int past = 0;
        var steps = new List<Step>();
        foreach (var (c, i) in chunks.Select((c, i) => (c, i)))
        {
            var p = Enumerable.Range(0, c).Select(j => past + j).ToArray();
            // Value rows far from unit RMS, so that a missing norm shows.
            steps.Add(new Step(c, past, (qi, Rnd.F(c * Hq * D, 10 + i)), (ki, Rnd.F(c * Hkv * D, 20 + i)),
                (vi, Rnd.F(c * Hkv * D, 30 + i).Select(x => 7f * x + 0.5f).ToArray()), (pos, p)));
            past += c;
        }

        bool f8 = cacheType.StartsWith("f8", StringComparison.Ordinal);
        IEnumerable<string>? labels = null;
        Diff.Check("Fusion.rope-qkv-vnorm", tg.B.Build(), steps, atol: f8 ? 5e-3 : 3e-4, rtol: f8 ? 2e-2 : 2e-3, maxTokens: chunks.Max(), ctx: ctx,
            what: $"{cacheType} D={D}", inspect: m => labels = [.. ConvChannelsLastTests.LaunchLabels(m.Segments[0]) ?? []]);
        if (TestSwitches.Provider == "cuda" && !Sharplight.Shaders.DiagnosticSwitches.NoRopeQkv && Sharplight.Shaders.DiagnosticSwitches.RopeQkvValueNorm
            && (!f8 || Sharplight.Shaders.DiagnosticSwitches.RopeQkvWarpRows is not 0))
        {
            Assert.Contains(labels!, l => l.StartsWith("rope+qkv+cache_write", StringComparison.Ordinal));
            Assert.DoesNotContain(labels!, l => l.StartsWith("RmsNorm", StringComparison.Ordinal));
        }
    }

    /// <summary>
    /// A second attention reading the first layer's caches with its own query rope (shared KV layers, Gemma 3n / 4): the cache writes
    /// must still run before the first attention. Regression: rope_qkv merged them with the second layer's query rope.
    /// </summary>
    [Theory]
    [InlineData("f16", 64)]
    [InlineData("f32", 128)]
    public void SharedCacheReadByLaterLayer(string cacheType, int D)
    {
        Gpu.Require();
        int Hq = 4;
        int Hkv = 2;
        int ctx = 32;
        var tg = new TG();
        var T = TG.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var vi = tg.InF("v", T, Hkv, D);
        var pos = tg.In("pos", DataType.I32, T, 1);
        var rope = Attributes.From(("dims", D), ("base", 10000f), ("style", "neox"));
        var q = tg.B.Emit1("Rope", [tg.B.RmsNorm(qi, tg.RandW("qn", DataType.F32, 1f, D), 1e-6f), pos], rope);
        var k = tg.B.Emit1("Rope", [tg.B.RmsNorm(ki, tg.RandW("kn", DataType.F32, 1f, D), 1e-6f), pos], rope);
        var ct = DataType.Get(cacheType);
        var kc = tg.State("kc", ct, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", ct, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        tg.B.CacheWrite(kc, k); tg.B.CacheWrite(vc, vi);
        var first = tg.B.CachedAttention(q, kc, vc, 1f / MathF.Sqrt(D));
        var q2 = tg.B.Emit1("Rope", [tg.B.RmsNorm(first, tg.RandW("qn2", DataType.F32, 1f, D), 1e-6f), pos], rope);
        tg.B.Output("o1", first);
        tg.B.Output("o2", tg.B.CachedAttention(q2, kc, vc, 1f / MathF.Sqrt(D)));
        int[] chunks = [5, 1, 3, 1];
        int past = 0;
        var steps = new List<Step>();
        foreach (var (c, i) in chunks.Select((c, i) => (c, i)))
        {
            var p = Enumerable.Range(0, c).Select(j => past + j).ToArray();
            steps.Add(new Step(c, past, (qi, Rnd.F(c * Hq * D, 10 + i)), (ki, Rnd.F(c * Hkv * D, 20 + i)), (vi, Rnd.F(c * Hkv * D, 30 + i)), (pos, p)));
            past += c;
        }
        Diff.Check("Fusion.shared-cache", tg.B.Build(), steps, atol: 3e-4, rtol: 2e-3, maxTokens: 8, ctx: ctx, what: $"{cacheType} D={D}");
    }

    /// <summary>
    /// A layer that writes its key cache before it computes its values and queries (Moonshine's decoder: k, v, then q; partial GPT-J
    /// rope). Regression (#981): CUDA's rope_qkv launch ran at the key write's place and read the value and query rows before they existed.
    /// </summary>
    [Theory]
    [InlineData("f32", 36, 32)]
    [InlineData("f16", 64, 64)]
    public void KeysWrittenBeforeValuesAndQueries(string cacheType, int D, int rot)
    {
        Gpu.Require();
        int H = 4;
        int K = H * D;
        int ctx = 32;
        var tg = new TG();
        var T = TG.T;
        var x = tg.InF("x", T, K);
        var pos = tg.In("pos", DataType.I32, T, 1);
        var rope = Attributes.From(("dims", rot), ("base", 10000f), ("style", "gptj"));
        var ct = DataType.Get(cacheType);
        var kc = tg.State("kc", ct, StateKind.KeyCache, Dim.Sym("ctx"), H, D);
        var vc = tg.State("vc", ct, StateKind.ValueCache, Dim.Sym("ctx"), H, D);
        var h = tg.B.Mul(x, x);
        Value Heads(string name) => tg.B.Reshape(tg.B.MatMul(h, tg.RandW(name, DataType.F32, 0.1f, K, K)), 0, H, D);
        tg.B.CacheWrite(kc, tg.B.Emit1("Rope", [Heads("wk"), pos], rope));
        tg.B.CacheWrite(vc, Heads("wv"));
        var q = tg.B.Emit1("Rope", [Heads("wq"), pos], rope);
        tg.B.Output("o", tg.B.CachedAttention(q, kc, vc, 1f / MathF.Sqrt(D)));
        int[] chunks = [5, 1, 3, 1];
        int past = 0;
        var steps = new List<Step>();
        foreach (var (c, i) in chunks.Select((c, i) => (c, i)))
        {
            var p = Enumerable.Range(0, c).Select(j => past + j).ToArray();
            steps.Add(new Step(c, past, (x, Rnd.F(c * K, 10 + i)), (pos, p)));
            past += c;
        }

        Diff.Check("Fusion.keys-first", tg.B.Build(), steps, atol: 3e-4, rtol: 2e-3, maxTokens: 8, ctx: ctx, what: $"{cacheType} D={D} rot={rot}");
    }

    /// <summary>
    /// f16 caches stored as whole 32-bit words (#2290): <c>rope_row</c> writes two pairs per lane when D and the rotated dimensions are
    /// multiples of 4 (NEOX: a word of the first half and its partner word at + rot / 2), <c>cache_write</c> two values per thread when its
    /// row is even (also across heads of odd size). The other shapes keep the 16-bit stores; all match the CPU reference.
    /// </summary>
    [Theory]
    [InlineData(64, 32, "neox", 2)]
    [InlineData(64, 32, "gptj", 2)]
    [InlineData(36, 36, "neox", 2)]
    [InlineData(68, 20, "neox", 1)]
    [InlineData(34, 34, "neox", 2)]  // D % 4 != 0: 16-bit stores
    [InlineData(32, 18, "gptj", 2)]  // rot % 4 != 0: 16-bit stores
    [InlineData(35, 0, "", 2)]       // no rope; cache_write words span two heads of 35
    [InlineData(35, 0, "", 1)]       // odd rows: 16-bit stores
    public void F16CacheWordStores(int D, int rot, string style, int Hkv)
    {
        Gpu.Require();
        int Hq = 2 * Hkv;
        int ctx = 32;
        var tg = new TG();
        var T = TG.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var vi = tg.InF("v", T, Hkv, D);
        var pos = tg.In("pos", DataType.I32, T, 1);
        var kc = tg.State("kc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", DataType.F16, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        var q = qi;
        if (rot > 0)
        {
            var rope = Attributes.From(("dims", rot), ("base", 10000f), ("style", style));
            tg.B.CacheWrite(kc, tg.B.Emit1("Rope", [ki, pos], rope));
            q = tg.B.Emit1("Rope", [qi, pos], rope);
        }
        else
        {
            tg.B.CacheWrite(kc, ki);
        }

        tg.B.CacheWrite(vc, vi);
        tg.B.Output("o", tg.B.CachedAttention(q, kc, vc, 1f / MathF.Sqrt(D)));
        int[] chunks = [5, 1, 3, 1];
        int past = 0;
        var steps = new List<Step>();
        foreach (var (c, i) in chunks.Select((c, i) => (c, i)))
        {
            var p = Enumerable.Range(0, c).Select(j => past + j).ToArray();
            steps.Add(new Step(c, past, (qi, Rnd.F(c * Hq * D, 10 + i)), (ki, Rnd.F(c * Hkv * D, 20 + i)), (vi, Rnd.F(c * Hkv * D, 30 + i)), (pos, p)));
            past += c;
        }

        Diff.Check("Fusion.f16-cache-words", tg.B.Build(), steps, atol: 3e-4, rtol: 2e-3, maxTokens: 8, ctx: ctx, what: $"D={D} rot={rot} {style} Hkv={Hkv}");
    }

    /// <summary>
    /// f8e4m3_b32 caches written by the merged q / k / v launch (#1076, CUDA's <c>rope_qkv</c> warp form with <c>CACHE_F8</c>): the attention
    /// output of the merged graph is bit for bit that of the same graph with the key rope's rows also read elsewhere, which keeps the
    /// rope, <c>cache_write_q</c> for keys and values and the query rope as separate launches (so both caches hold the same bytes), and
    /// matches the CPU reference. Partial and GPT-J ropes, with and without the q / k norms, chunks of 1-70 rows; f8e4m3 caches (#1956,
    /// <c>CACHE_F8 = 2</c>: the values' codes without a scale) the same way, also with static per-tensor scales (#1975, <c>f8e4m3*</c>: the
    /// codes of k / k_scale and v / v_scale, the query rows of the prompt's f16 form carrying k_scale).
    /// </summary>
    [Theory]
    [InlineData(128, 128, "neox", true, "f8e4m3_b32")]
    [InlineData(64, 64, "neox", false, "f8e4m3_b32")]
    [InlineData(128, 64, "neox", true, "f8e4m3_b32")]
    [InlineData(256, 128, "gptj", false, "f8e4m3_b32")]
    [InlineData(64, 32, "gptj", true, "f8e4m3_b32")]
    [InlineData(128, 128, "neox", true, "f8e4m3")]
    [InlineData(64, 32, "gptj", false, "f8e4m3")]
    [InlineData(128, 128, "neox", true, "f8e4m3*")]   // static per-tensor scales (#1975): k_scale 0.0371, v_scale 2.75
    [InlineData(64, 32, "gptj", false, "f8e4m3*")]
    public void Fp8CacheFromRopeQkvMatchesCacheWriteQ(int D, int rot, string style, bool norm, string cacheType)
    {
        bool scaled = cacheType.EndsWith('*');
        var fp8 = DataType.Get(cacheType.TrimEnd('*'));
        Gpu.RequireCuda();
        int Hq = 8;
        int Hkv = 2;
        int ctx = 128;
        (ComputeGraph Graph, Value Q, Value K, Value V, Value Pos) Build(bool separate)
        {
            var tg = new TG();
            var T = TG.T;
            var qi = tg.InF("q", T, Hq, D);
            var ki = tg.InF("k", T, Hkv, D);
            var vi = tg.InF("v", T, Hkv, D);
            var pos = tg.In("pos", DataType.I32, T, 1);
            var rope = Attributes.From(("dims", rot), ("base", 10000f), ("style", style));
            var q = tg.B.Emit1("Rope", [norm ? tg.B.RmsNorm(qi, tg.RandW("qn", DataType.F32, 1f, D), 1e-6f) : qi, pos], rope);
            var k = tg.B.Emit1("Rope", [norm ? tg.B.RmsNorm(ki, tg.RandW("kn", DataType.F32, 1f, D), 1e-6f) : ki, pos], rope);
            var kc = tg.State("kc", fp8, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
            var vc = tg.State("vc", fp8, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
            if (scaled)
            {
                kc.State!.KvScale = 0.0371f;
                vc.State!.KvScale = 2.75f;
            }

            tg.B.CacheWrite(kc, k);
            tg.B.CacheWrite(vc, vi);
            tg.B.Output("o", tg.B.CachedAttention(q, kc, vc, 1f / MathF.Sqrt(D)));
            if (separate)
            {
                tg.B.Output("k", k);
            }

            return (tg.B.Build(), qi, ki, vi, pos);
        }

        int[] chunks = [5, 1, 70, 3, 1];
        List<Step> Steps(Value qi, Value ki, Value vi, Value pos)
        {
            int past = 0;
            var steps = new List<Step>();
            foreach (var (c, i) in chunks.Select((c, i) => (c, i)))
            {
                var p = Enumerable.Range(0, c).Select(j => past + j).ToArray();
                steps.Add(new Step(c, past, (qi, Rnd.F(c * Hq * D, 10 + i)), (ki, Rnd.F(c * Hkv * D, 20 + i)), (vi, Rnd.F(c * Hkv * D, 30 + i)), (pos, p)));
                past += c;
            }

            return steps;
        }

        var merged = Build(separate: false);
        var split = Build(separate: true);
        var mergedSteps = Steps(merged.Q, merged.K, merged.V, merged.Pos);
        IEnumerable<string>? labels = null;
        IEnumerable<string>? splitLabels = null;
        Diff.Check("Fusion.rope-qkv-f8", merged.Graph, mergedSteps, atol: 5e-3, rtol: 2e-2, maxTokens: chunks.Max(), ctx: ctx,
            what: $"{cacheType} D={D} rot={rot} {style} norm={norm}", inspect: m => labels = [.. ConvChannelsLastTests.LaunchLabels(m.Segments[0]) ?? []]);
        Diff.Check("Fusion.rope-qkv-f8.split", split.Graph, Steps(split.Q, split.K, split.V, split.Pos), atol: 5e-3, rtol: 2e-2, maxTokens: chunks.Max(),
            ctx: ctx, what: $"D={D} rot={rot} {style} norm={norm}", inspect: m => splitLabels = [.. ConvChannelsLastTests.LaunchLabels(m.Segments[0]) ?? []]);
        if (!Sharplight.Shaders.DiagnosticSwitches.NoRopeQkv && Sharplight.Shaders.DiagnosticSwitches.RopeQkvWarpRows is not 0)
        {
            Assert.Contains(labels!, l => l.StartsWith("rope+qkv+cache_write", StringComparison.Ordinal));
        }

        Assert.DoesNotContain(splitLabels!, l => l.StartsWith("rope+qkv+cache_write", StringComparison.Ordinal));
        var a = Diff.RunVulkan(merged.Graph, mergedSteps, maxTokens: chunks.Max(), ctx: ctx);
        var b = Diff.RunVulkan(split.Graph, Steps(split.Q, split.K, split.V, split.Pos), maxTokens: chunks.Max(), ctx: ctx);
        for (int s = 0; s < chunks.Length; s++)
        {
            int n = a[s].Length;
            for (int i = 0; i < n; i++)
            {
                Assert.True(BitConverter.SingleToInt32Bits(a[s][i]) == BitConverter.SingleToInt32Bits(b[s][i]),
                    $"step {s} o[{i}]: merged {a[s][i]:R} vs separate {b[s][i]:R}");
            }
        }
    }
}
