using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>Packed-sequence ops of embedding graphs (Attention with i32 spans, SequencePool): Vulkan vs. the CPU oracle.</summary>
public sealed class PackedSequenceTests
{
    private static int[] RowSpans(int[] lengths)
    {
        var spans = new int[lengths.Sum() * 2];
        int first = 0;
        foreach (int len in lengths)
        {
            for (int t = first; t < first + len; t++)
            {
                spans[t * 2] = first;
                spans[t * 2 + 1] = len;
            }
            first += len;
        }
        return spans;
    }

    // Short batches take the scalar kernel, long ones the tensor-core flash kernel (32-row blocks straddling sequences).
    [Theory]
    [InlineData(false, 4, 4, 64, 64, new[] { 3, 1, 2 })]
    [InlineData(true, 4, 4, 64, 64, new[] { 3, 1, 2 })]
    [InlineData(false, 12, 12, 64, 64, new[] { 7, 40, 1, 33, 64, 19 })]
    [InlineData(true, 16, 8, 128, 128, new[] { 7, 40, 1, 33, 64, 19 })]
    [InlineData(false, 6, 2, 32, 32, new[] { 100, 3, 50 })]
    [InlineData(true, 8, 2, 64, 64, new[] { 29, 31, 2, 90 })]
    [InlineData(true, 4, 2, 12, 12, new[] { 7, 40, 1, 33 })]   // head size not a multiple of 8
    public void AttentionWithinSpans(bool causal, int Hq, int Hkv, int D, int Dv, int[] lengths)
        => CheckSpans(causal, Hq, Hkv, D, Dv, lengths, window: 0, alibiSlopes: null);

    /// <summary>Sliding windows (symmetric when bidirectional) and ALiBi biases within packed sequences, on the scalar and flash kernels.</summary>
    [Theory]
    [InlineData(false, 3, false, new[] { 3, 1, 2 })]
    [InlineData(true, 3, false, new[] { 3, 1, 2 })]
    [InlineData(false, 0, true, new[] { 3, 1, 2 })]
    [InlineData(false, 9, false, new[] { 7, 40, 1, 33, 64, 19 })]
    [InlineData(true, 9, false, new[] { 7, 40, 1, 33, 64, 19 })]
    [InlineData(false, 0, true, new[] { 7, 40, 1, 33, 64, 19 })]
    [InlineData(true, 0, true, new[] { 7, 40, 1, 33, 64, 19 })]
    [InlineData(false, 17, true, new[] { 29, 31, 2, 90 })]
    public void AttentionWithinSpansWindowAlibi(bool causal, int window, bool alibi, int[] lengths)
        => CheckSpans(causal, 8, 4, 64, 64, lengths, window, alibi ? [0.5f, 0.25f, 0.125f, 0.0625f, 0.03125f, 0.7f, 0.35f, 0.09f] : null);

    /// <summary>
    /// DeBERTa's disentangled bias (see <see cref="DisentangledAttention"/>) within packed sequences: short batches on the per-(head, query)
    /// kernel, long ones on <c>fa</c> (DIS_BIAS, #275), against the CPU oracle.
    /// </summary>
    [Theory]
    [InlineData(4, 4, 64, new[] { 3, 1, 2 })]
    [InlineData(12, 12, 64, new[] { 7, 40, 1, 33, 64, 19 })]
    [InlineData(8, 2, 32, new[] { 29, 31, 2, 90 })]
    public void AttentionWithinSpansDisentangled(int Hq, int Hkv, int D, int[] lengths)
        => CheckDisentangled(Hq, Hkv, D, lengths, f16Products: false);

    // f16 products (#397): bidirectional spans and the disentangled bias on fe's register softmax (FE_REG, 128-query blocks over many
    // sequences) where the device has the MMA fragment layout, else on its staged softmax with single f16 products.
    [Theory]
    [InlineData(8, 4, 64, new[] { 7, 40, 1, 33, 64, 19, 90 })]
    [InlineData(12, 12, 64, new[] { 130, 3, 60, 2, 40 })]
    [InlineData(4, 2, 128, new[] { 29, 31, 2, 90, 0, 50 })]
    public void AttentionWithinSpansF16Products(int Hq, int Hkv, int D, int[] lengths)
        => CheckSpans(false, Hq, Hkv, D, D, lengths, window: 0, alibiSlopes: null, f16Products: true);

    [Theory]
    [InlineData(12, 12, 64, new[] { 7, 40, 1, 33, 64, 19, 90 })]
    [InlineData(8, 2, 32, new[] { 130, 3, 60, 2, 40 })]
    public void AttentionWithinSpansDisentangledF16Products(int Hq, int Hkv, int D, int[] lengths)
        => CheckDisentangled(Hq, Hkv, D, lengths, f16Products: true);

    /// <summary>
    /// The disentangled bias beside an f32 mask instead of spans (#1550: ONNX DeBERTa exports fused by AttentionFusion, one sequence with an
    /// [T, T] or a key mask [T]): short sequences on the per-(head, query) kernel, long ones on the flash kernels.
    /// </summary>
    [Theory]
    [InlineData(4, 64, 7, true)]
    [InlineData(12, 64, 150, true)]
    [InlineData(12, 64, 150, false)]
    public void AttentionDisentangledWithMask(int H, int D, int T, bool perRow)
    {
        int W = 24;
        long[] index = [.. Enumerable.Range(-(T - 1), 2 * T - 1).Select(d => (long)Math.Clamp(d + W / 2, 0, W - 1))];
        var tg = new TG();
        var q = tg.InF("q", T, H, D);
        var k = tg.InF("k", T, H, D);
        var v = tg.InF("v", T, H, D);
        var mask = perRow ? tg.InF("mask", T, T) : tg.InF("mask", T);
        var bias = tg.InF("bias", T, H, 2 * W);
        var attrs = Attributes.From(("scale", 1f / MathF.Sqrt(D)), ("causal", false), (DisentangledAttention.IndexAttribute, index));
        tg.B.Output("o", tg.B.Emit1("Attention", [q, k, v, mask, bias], attrs));
        int maskElements = perRow ? T * T : T;
        var maskValues = Rnd.F(maskElements, 5);
        for (int i = 0; i < maskElements; i++)
        {
            maskValues[i] = maskValues[i] < -0.5f ? -1e9f : maskValues[i];   // about a quarter of the keys removed
        }

        var step = new Step(T, 0, (q, Rnd.F(T * H * D, 1)), (k, Rnd.F(T * H * D, 2)), (v, Rnd.F(T * H * D, 3)), (mask, maskValues),
            (bias, Rnd.F(T * H * 2 * W, 4)));
        Diff.Check("Attention.mask.disentangled", tg.B.Build(), step, atol: 3e-3, rtol: 1e-2, maxTokens: 512,
            what: $"H={H} D={D} T={T} perRow={perRow}");
    }

    /// <summary>
    /// The disentangled bias in the batched form (#1569: DeBERTa exports at batch B, bias rows [B·R, H, 2W]) beside a per-sequence mask
    /// [B·R, R] or a key mask [B·R]: few rows on the per-(head, query) kernel, more on the flash kernels (<c>fe</c> / <c>fa</c>, grid z the sequences).
    /// </summary>
    [Theory]
    [InlineData(4, 64, 3, 7, true)]
    [InlineData(12, 64, 2, 150, true)]
    [InlineData(12, 64, 4, 70, false)]
    public void BatchedAttentionDisentangled(int H, int D, int batch, int R, bool perRow)
    {
        int W = 24;
        int T = batch * R;
        long[] index = [.. Enumerable.Range(-(R - 1), 2 * R - 1).Select(d => (long)Math.Clamp(d + W / 2, 0, W - 1))];
        var tg = new TG();
        var q = tg.InF("q", T, H, D);
        var k = tg.InF("k", T, H, D);
        var v = tg.InF("v", T, H, D);
        var mask = perRow ? tg.InF("mask", T, R) : tg.InF("mask", T);
        var bias = tg.InF("bias", T, H, 2 * W);
        var attrs = Attributes.From(("scale", 1f / MathF.Sqrt(D)), ("causal", false), (DisentangledAttention.IndexAttribute, index),
            (BatchedAttention.RowsAttribute, (long)R), (BatchedAttention.KeysAttribute, (long)R));
        tg.B.Output("o", tg.B.Emit1("Attention", [q, k, v, mask, bias], attrs));
        int maskElements = perRow ? T * R : T;
        var maskValues = Rnd.F(maskElements, 5);
        for (int i = 0; i < maskElements; i++)
        {
            maskValues[i] = maskValues[i] < -0.5f ? -1e9f : maskValues[i];   // about a quarter of the keys removed
        }

        var step = new Step(T, 0, (q, Rnd.F(T * H * D, 1)), (k, Rnd.F(T * H * D, 2)), (v, Rnd.F(T * H * D, 3)), (mask, maskValues),
            (bias, Rnd.F(T * H * 2 * W, 4)));
        Diff.Check("Attention.batched.disentangled", tg.B.Build(), step, atol: 3e-3, rtol: 1e-2, maxTokens: 512,
            what: $"H={H} D={D} B={batch} R={R} perRow={perRow}");
    }

    private static void CheckDisentangled(int Hq, int Hkv, int D, int[] lengths, bool f16Products)
    {
        int T = lengths.Sum();
        int W = 24;
        long[] index = [.. Enumerable.Range(-20, 41).Select(d => (long)Math.Min(W - 1, Math.Abs(d) + (d < 0 ? 3 : 0)))];
        var tg = new TG();
        var Tm = TG.T;
        var q = tg.InF("q", Tm, Hq, D);
        var k = tg.InF("k", Tm, Hkv, D);
        var v = tg.InF("v", Tm, Hkv, D);
        var s = tg.In("spans", DataType.I32, Tm, 2);
        var bias = tg.InF("bias", Tm, Hq, 2 * W);
        var attrs = Attributes.From(("scale", 1f / MathF.Sqrt(D)), ("causal", false), (DisentangledAttention.IndexAttribute, index),
            (StandardOps.F16ProductsAttribute, f16Products));
        tg.B.Output("o", tg.B.Emit1("Attention", [q, k, v, s, bias], attrs));
        var step = new Step(T, 0, (q, Rnd.F(T * Hq * D, 1)), (k, Rnd.F(T * Hkv * D, 2)), (v, Rnd.F(T * Hkv * D, 3)), (s, RowSpans(lengths)),
            (bias, Rnd.F(T * Hq * 2 * W, 4)));
        Diff.Check("Attention.spans.disentangled", tg.B.Build(), step, atol: 3e-3, rtol: 1e-2, maxTokens: 512,
            what: $"Hq={Hq} Hkv={Hkv} D={D} f16={f16Products} [{string.Join(",", lengths)}]");
    }

    private static void CheckSpans(bool causal, int Hq, int Hkv, int D, int Dv, int[] lengths, int window, float[]? alibiSlopes, bool f16Products = false)
    {
        int T = lengths.Sum();
        var tg = new TG();
        var Tm = TG.T;
        var q = tg.InF("q", Tm, Hq, D);
        var k = tg.InF("k", Tm, Hkv, D);
        var v = tg.InF("v", Tm, Hkv, Dv);
        var s = tg.In("spans", DataType.I32, Tm, 2);
        var attrs = new List<(string, object)> { ("scale", 1f / MathF.Sqrt(D)), ("causal", causal), (StandardOps.F16ProductsAttribute, f16Products) };
        if (window > 0)
        {
            attrs.Add(("window", window));
        }

        if (alibiSlopes is not null)
        {
            attrs.Add(("alibi_slopes", alibiSlopes));
        }

        tg.B.Output("o", tg.B.Emit1("Attention", [q, k, v, s], Attributes.From([.. attrs])));
        var step = new Step(T, 0, (q, Rnd.F(T * Hq * D, 1)), (k, Rnd.F(T * Hkv * D, 2)), (v, Rnd.F(T * Hkv * Dv, 3)), (s, RowSpans(lengths)));
        // The flash kernel runs Q/K/P in f16.
        Diff.Check("Attention.spans", tg.B.Build(), step, atol: 3e-3, rtol: 1e-2, maxTokens: 512,
            what: $"causal={causal} f16={f16Products} Hq={Hq} Hkv={Hkv} D={D} window={window} alibi={alibiSlopes is not null} [{string.Join(",", lengths)}]");
    }

    /// <summary>
    /// Prefix spans [T, 4] (#2074, <see cref="PrefixSpans"/>): a shared prefix of P rows leads the pass, each sequence after it sees the prefix and
    /// its own rows (the last sequence none of the prefix). Short passes take the scalar kernel, long ones <c>fa</c>, whose blocks read the
    /// prefix tiles, skip the gap and read their own tiles.
    /// </summary>
    [Theory]
    [InlineData(false, 4, 2, 64, 5, new[] { 3, 1, 2 })]
    [InlineData(false, 8, 4, 64, 75, new[] { 7, 40, 1, 33, 64, 19 })]
    [InlineData(true, 8, 4, 64, 75, new[] { 7, 40, 1, 33, 64, 19, 130 })]
    [InlineData(true, 16, 8, 128, 32, new[] { 90, 2, 50, 64 })]
    [InlineData(false, 4, 2, 12, 40, new[] { 29, 31, 2, 90 })]   // head size not a multiple of 8
    public void AttentionWithPrefixSpans(bool f16Products, int Hq, int Hkv, int D, int prefix, int[] lengths)
    {
        int T = prefix + lengths.Sum();
        var spans = new int[T * 4];
        for (int t = 0; t < prefix; t++)
        {
            spans[t * 4 + 3] = prefix;
        }

        int first = prefix;
        for (int i = 0; i < lengths.Length; i++)
        {
            bool shares = i < lengths.Length - 1;
            for (int t = first; t < first + lengths[i]; t++)
            {
                spans[t * 4 + 1] = shares ? prefix : 0;
                spans[t * 4 + 2] = first;
                spans[t * 4 + 3] = lengths[i];
            }

            first += lengths[i];
        }

        var tg = new TG();
        var Tm = TG.T;
        var q = tg.InF("q", Tm, Hq, D);
        var k = tg.InF("k", Tm, Hkv, D);
        var v = tg.InF("v", Tm, Hkv, D);
        var s = tg.In("spans", DataType.I32, Tm, PrefixSpans.Columns);
        var attrs = Attributes.From(("scale", 1f / MathF.Sqrt(D)), ("causal", true), (StandardOps.F16ProductsAttribute, f16Products));
        tg.B.Output("o", tg.B.Emit1("Attention", [q, k, v, s], attrs));
        var step = new Step(T, 0, (q, Rnd.F(T * Hq * D, 1)), (k, Rnd.F(T * Hkv * D, 2)), (v, Rnd.F(T * Hkv * D, 3)), (s, spans));
        Diff.Check("Attention.prefixSpans", tg.B.Build(), step, atol: 3e-3, rtol: 1e-2, maxTokens: 512,
            what: $"f16={f16Products} Hq={Hq} Hkv={Hkv} D={D} prefix={prefix} [{string.Join(",", lengths)}]");
    }

    [Theory]
    [InlineData(2), InlineData(40)]
    public void CrossAttentionWithSpans(int queries)
    {
        // Pooling-style cross attention: a few query rows each attending one span of a longer key sequence.
        int H = 4;
        int D = 32;
        int S = 96;
        var tg = new TG();
        var Sm = TG.T;
        var Qm = Dim.Sym("R");
        var q = tg.InF("q", Qm, H, D);
        var k = tg.InF("k", Sm, H, D);
        var v = tg.InF("v", Sm, H, D);
        var s = tg.In("spans", DataType.I32, Qm, 2);
        tg.B.Output("o", tg.B.Emit1("Attention", [q, k, v, s], Attributes.From(("scale", 0.2f))));
        var spans = new int[queries * 2];
        for (int i = 0; i < queries; i++)
        {
            int a = (i * 13) % 60;
            spans[i * 2] = a;
            spans[i * 2 + 1] = 1 + (i * 7) % (S - a - 1);
        }
        var step = new Step(S, 0, (q, Rnd.F(queries * H * D, 1)), (k, Rnd.F(S * H * D, 2)), (v, Rnd.F(S * H * D, 3)), (s, spans)) { R = queries };
        Diff.Check("Attention.cross", tg.B.Build(), step, atol: 3e-3, rtol: 1e-2, maxTokens: 128, what: $"queries={queries}");
    }

    /// <summary>
    /// #1582: two packed evaluations over a longer K/V buffer (token2wav's flow caches): rows 0..F-1 attend
    /// [A - F, A + C), rows F..2F-1 [R + A - F, R + A + C), so the first 64-query block holds rows of both spans and its key range (the
    /// union) covers the K/V rows between them, which are zero (an unwritten state) — tiles with no visible key for half the block's rows.
    /// </summary>
    [Theory]
    [InlineData(50, 302, false)]
    [InlineData(50, 402, false)]
    [InlineData(50, 302, true)]
    [InlineData(50, 402, true)]
    public void AttentionSpansOverZeroKeysBetweenSpans(int F, int C, bool f16Products)
    {
        int H = 8;
        int D = 64;
        int R = 514;
        int A = 100;
        int rows = 2 * F, keys = 2 * R;
        var tg = new TG();
        var Qm = Dim.Sym("R");
        var q = tg.InF("q", Qm, H, D);
        var k = tg.InF("k", TG.T, H, D);
        var v = tg.InF("v", TG.T, H, D);
        var s = tg.In("spans", DataType.I32, Qm, 2);
        tg.B.Output("o", tg.B.Emit1("Attention", [q, k, v, s],
            Attributes.From(("scale", 1f / MathF.Sqrt(D)), ("causal", false), (StandardOps.F16ProductsAttribute, f16Products))));
        var spans = new int[rows * 2];
        for (int t = 0; t < rows; t++)
        {
            spans[t * 2] = (t < F ? 0 : R) + A - F;
            spans[t * 2 + 1] = F + C;
        }

        // Keys / values only where a span reads them; the rest stays zero.
        float[] kd = Rnd.F(keys * H * D, 2), vd = Rnd.F(keys * H * D, 3);
        for (int j = 0; j < keys; j++)
        {
            bool read = (j >= A - F && j < A + C) || (j >= R + A - F && j < R + A + C);
            if (!read)
            {
                Array.Clear(kd, j * H * D, H * D);
                Array.Clear(vd, j * H * D, H * D);
            }
        }

        var step = new Step(keys, 0, (q, Rnd.F(rows * H * D, 1)), (k, kd), (v, vd), (s, spans)) { R = rows };
        Diff.Check("Attention.spans.gap", tg.B.Build(), step, atol: 3e-3, rtol: 1e-2, maxTokens: keys,
            what: $"F={F} C={C} f16={f16Products}");
    }

    [Theory]
    [InlineData("mean"), InlineData("sum"), InlineData("max"), InlineData("first"), InlineData("last")]
    public void SequencePool(string mode)
    {
        int D = 72;
        int[] spans = [0, 3, 3, 1, 4, 0, 4, 30, 34, 5];
        var tg = new TG();
        var Tm = TG.T;
        var Bm = Dim.Sym("R");
        var x = tg.InF("x", Tm, D);
        var s = tg.In("spans", DataType.I32, Bm, 2);
        tg.B.Output("y", tg.B.Emit1("SequencePool", [x, s], Attributes.From(("mode", mode))));
        var step = new Step(41, 0, (x, Rnd.F(41 * D, 9)), (s, spans)) { R = spans.Length / 2 };
        Diff.Check("SequencePool", tg.B.Build(), step, atol: 1e-5, rtol: 1e-5, what: mode);
    }
}
