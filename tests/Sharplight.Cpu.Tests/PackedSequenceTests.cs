using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>Packed-sequence ops (embedding graphs): Attention with i32 row spans and SequencePool, against naive references.</summary>
public class PackedSequenceTests
{
    private static (int[] Spans, int Total) RowSpans(int[] lengths)
    {
        int total = lengths.Sum();
        int first = 0;
        var spans = new int[total * 2];
        foreach (int len in lengths)
        {
            for (int t = first; t < first + len; t++)
            {
                spans[t * 2] = first;
                spans[t * 2 + 1] = len;
            }
            first += len;
        }
        return (spans, total);
    }

    private static float[] Slice(float[] a, int row0, int rows, int rowLen) => a.AsSpan(row0 * rowLen, rows * rowLen).ToArray();

    [Theory]
    [InlineData(false, 4, 2), InlineData(true, 4, 2), InlineData(false, 3, 3), InlineData(true, 2, 1)]
    public void AttentionWithinSpans(bool causal, int Hq, int Hkv)
    {
        int D = 16;
        int Dv = 8;
        float scale = 0.25f;
        int[] lengths = [5, 1, 9, 3];
        var (spans, T) = RowSpans(lengths);
        var q = Kit.Rand(T * Hq * D, 1);
        var k = Kit.Rand(T * Hkv * D, 2);
        var v = Kit.Rand(T * Hkv * Dv, 3);
        var tg = new TestGraph();
        var Tm = TestGraph.T;
        var qi = tg.InF("q", Tm, Hq, D);
        var ki = tg.InF("k", Tm, Hkv, D);
        var vi = tg.InF("v", Tm, Hkv, Dv);
        var si = tg.In("spans", DataType.I32, Tm, 2);
        tg.B.Output("o", tg.B.Emit1("Attention", [qi, ki, vi, si], Attributes.From(("scale", scale), ("causal", causal))));
        using var m = Kit.Compile(tg.B.Build());
        Kit.Set(m, qi, q);
        Kit.Set(m, ki, k);
        Kit.Set(m, vi, v);
        Kit.Set(m, si, spans);
        var p = Kit.P(T);
        m.Run(p);
        var got = Kit.Out(m, "o", p);
        var exp = new List<float>();
        int first = 0;
        foreach (int len in lengths)
        {
            exp.AddRange(Ref.Attention(Slice(q, first, len, Hq * D), len, Hq, D, Slice(k, first, len, Hkv * D), Slice(v, first, len, Hkv * Dv), len, Hkv, Dv, scale, 0, causal));
            first += len;
        }
        Kit.AssertClose([.. exp], got, 2e-5, 2e-4);
    }

    /// <summary>
    /// Prefix spans [T, 4] (#2074): a shared prefix leads the pass, every sequence but the last sees it; each sequence's rows match causal
    /// attention over its own copy of prefix + sequence, the prefix rows causal attention over the prefix alone.
    /// </summary>
    [Theory]
    [InlineData(4, 2, 6), InlineData(2, 1, 1)]
    public void AttentionWithPrefixSpans(int Hq, int Hkv, int prefix)
    {
        int D = 16;
        float scale = 0.25f;
        int[] lengths = [5, 1, 9, 3];
        int T = prefix + lengths.Sum();
        var spans = new int[T * 4];
        for (int t = 0; t < prefix; t++)
        {
            spans[t * 4 + 3] = prefix;
        }

        int first = prefix;
        for (int i = 0; i < lengths.Length; i++)
        {
            for (int t = first; t < first + lengths[i]; t++)
            {
                spans[t * 4 + 1] = i < lengths.Length - 1 ? prefix : 0;
                spans[t * 4 + 2] = first;
                spans[t * 4 + 3] = lengths[i];
            }

            first += lengths[i];
        }

        var q = Kit.Rand(T * Hq * D, 1);
        var k = Kit.Rand(T * Hkv * D, 2);
        var v = Kit.Rand(T * Hkv * D, 3);
        var tg = new TestGraph();
        var Tm = TestGraph.T;
        var qi = tg.InF("q", Tm, Hq, D);
        var ki = tg.InF("k", Tm, Hkv, D);
        var vi = tg.InF("v", Tm, Hkv, D);
        var si = tg.In("spans", DataType.I32, Tm, PrefixSpans.Columns);
        tg.B.Output("o", tg.B.Emit1("Attention", [qi, ki, vi, si], Attributes.From(("scale", scale), ("causal", true))));
        using var m = Kit.Compile(tg.B.Build());
        Kit.Set(m, qi, q);
        Kit.Set(m, ki, k);
        Kit.Set(m, vi, v);
        Kit.Set(m, si, spans);
        var p = Kit.P(T);
        m.Run(p);
        var got = Kit.Out(m, "o", p);
        var exp = new List<float>(Ref.Attention(Slice(q, 0, prefix, Hq * D), prefix, Hq, D, Slice(k, 0, prefix, Hkv * D), Slice(v, 0, prefix, Hkv * D), prefix, Hkv, D, scale, 0, true));
        first = prefix;
        for (int i = 0; i < lengths.Length; i++)
        {
            int len = lengths[i];
            int shared = i < lengths.Length - 1 ? prefix : 0;
            float[] Pair(float[] x, int width) => [.. Slice(x, 0, shared, width), .. Slice(x, first, len, width)];
            var pair = Ref.Attention(Pair(q, Hq * D), shared + len, Hq, D, Pair(k, Hkv * D), Pair(v, Hkv * D), shared + len, Hkv, D, scale, 0, true);
            exp.AddRange(pair.AsSpan(shared * Hq * D).ToArray());
            first += len;
        }

        Kit.AssertClose([.. exp], got, 2e-5, 2e-4);
    }

    /// <summary>Sliding windows (symmetric when bidirectional) and ALiBi distance biases within packed sequences.</summary>
    [Theory]
    [InlineData(false, 3, false), InlineData(true, 3, false), InlineData(false, 0, true), InlineData(true, 0, true), InlineData(false, 4, true)]
    public void AttentionWithinSpansWindowAlibi(bool causal, int window, bool alibi)
    {
        int Hq = 4;
        int Hkv = 2;
        int D = 16;
        float scale = 0.25f;
        int[] lengths = [5, 1, 9, 3];
        var (spans, T) = RowSpans(lengths);
        var q = Kit.Rand(T * Hq * D, 1);
        var k = Kit.Rand(T * Hkv * D, 2);
        var v = Kit.Rand(T * Hkv * D, 3);
        float[]? slopes = alibi ? [0.5f, 0.25f, 0.125f, 0.0625f] : null;
        var tg = new TestGraph();
        var Tm = TestGraph.T;
        var qi = tg.InF("q", Tm, Hq, D);
        var ki = tg.InF("k", Tm, Hkv, D);
        var vi = tg.InF("v", Tm, Hkv, D);
        var si = tg.In("spans", DataType.I32, Tm, 2);
        var attrs = new List<(string, object)> { ("scale", scale), ("causal", causal) };
        if (window > 0)
        {
            attrs.Add(("window", window));
        }

        if (slopes is not null)
        {
            attrs.Add(("alibi_slopes", slopes));
        }

        tg.B.Output("o", tg.B.Emit1("Attention", [qi, ki, vi, si], Attributes.From([.. attrs])));
        using var m = Kit.Compile(tg.B.Build());
        Kit.Set(m, qi, q);
        Kit.Set(m, ki, k);
        Kit.Set(m, vi, v);
        Kit.Set(m, si, spans);
        var p = Kit.P(T);
        m.Run(p);
        var got = Kit.Out(m, "o", p);
        var exp = new List<float>();
        int first = 0;
        foreach (int len in lengths)
        {
            exp.AddRange(Ref.Attention(Slice(q, first, len, Hq * D), len, Hq, D, Slice(k, first, len, Hkv * D), Slice(v, first, len, Hkv * D), len, Hkv, D, scale, 0, causal,
                window: window, alibiSlopes: slopes));
            first += len;
        }
        Kit.AssertClose([.. exp], got, 2e-5, 2e-4);
    }

    /// <summary>
    /// DeBERTa's disentangled bias (see <see cref="DisentangledAttention"/>) within packed sequences, long enough for several key blocks and
    /// token blocks straddling sequences on the tiled path (#275), against a naive softmax.
    /// </summary>
    [Theory]
    [InlineData(4, 4), InlineData(4, 2), InlineData(3, 1)]
    public void AttentionWithinSpansDisentangled(int Hq, int Hkv) => CheckDisentangled(Hq, Hkv, 8, [5, 1, 40, 3, 70], batched: false);

    /// <summary>
    /// The disentangled bias in the batched form (<c>sequence_rows</c> = <c>sequence_keys</c>, #1569): bias rows [B·R, H, 2W], distances within
    /// each sequence, the same as packed spans of equal length. Value width 8 runs the tiled row / lane paths, 12 the general path.
    /// </summary>
    [Theory]
    [InlineData(4, 2, 8, 3, 2)]
    [InlineData(4, 4, 8, 4, 37)]
    [InlineData(3, 1, 8, 2, 70)]
    [InlineData(4, 2, 12, 3, 37)]
    public void BatchedAttentionDisentangled(int Hq, int Hkv, int Dv, int batch, int rows)
        => CheckDisentangled(Hq, Hkv, Dv, [.. Enumerable.Repeat(rows, batch)], batched: true);

    private static void CheckDisentangled(int Hq, int Hkv, int Dv, int[] lengths, bool batched)
    {
        int D = 16;
        int W = 6;
        float scale = 0.25f;
        long[] index = [5, 4, 3, 2, 1, 0, 1, 2, 3];   // distances -4..4
        int R = (index.Length - 1) / 2;
        var (spans, T) = RowSpans(lengths);
        var q = Kit.Rand(T * Hq * D, 1);
        var k = Kit.Rand(T * Hkv * D, 2);
        var v = Kit.Rand(T * Hkv * Dv, 3);
        var bias = Kit.Rand(T * Hq * 2 * W, 4);
        var tg = new TestGraph();
        var Tm = TestGraph.T;
        var qi = tg.InF("q", Tm, Hq, D);
        var ki = tg.InF("k", Tm, Hkv, D);
        var vi = tg.InF("v", Tm, Hkv, Dv);
        var si = batched ? null : tg.In("spans", DataType.I32, Tm, 2);
        var bi = tg.InF("bias", Tm, Hq, 2 * W);
        var attributes = Attributes.From(("scale", scale), ("causal", false), (DisentangledAttention.IndexAttribute, index));
        if (batched)
        {
            attributes = attributes.With(BatchedAttention.RowsAttribute, (long)lengths[0]).With(BatchedAttention.KeysAttribute, (long)lengths[0]);
        }

        tg.B.Output("o", tg.B.Emit1("Attention", si is null ? [qi, ki, vi, bi] : [qi, ki, vi, si, bi], attributes));
        using var m = Kit.Compile(tg.B.Build(), maxTokens: T, ctx: T);
        Kit.Set(m, qi, q);
        Kit.Set(m, ki, k);
        Kit.Set(m, vi, v);
        if (si is not null)
        {
            Kit.Set(m, si, spans);
        }

        Kit.Set(m, bi, bias);
        var p = Kit.P(T);
        m.Run(p);
        var got = Kit.Out(m, "o", p);
        var exp = new float[T * Hq * Dv];
        for (int t = 0; t < T; t++)
        {
            int first = spans[t * 2];
            int count = spans[t * 2 + 1];
            for (int h = 0; h < Hq; h++)
            {
                int hk = h / (Hq / Hkv);
                var scores = new double[count];
                for (int j = 0; j < count; j++)
                {
                    int key = first + j;
                    double dot = 0;
                    for (int i = 0; i < D; i++)
                    {
                        dot += q[(t * Hq + h) * D + i] * k[(key * Hkv + hk) * D + i];
                    }

                    long column = index[Math.Clamp(t - key, -R, R) + R];
                    scores[j] = dot * scale + bias[(t * Hq + h) * 2 * W + column] + bias[(key * Hq + h) * 2 * W + W + column];
                }

                double max = scores.Max();
                double sum = scores.Sum(x => Math.Exp(x - max));
                for (int c = 0; c < Dv; c++)
                {
                    double o = 0;
                    for (int j = 0; j < count; j++)
                    {
                        o += Math.Exp(scores[j] - max) / sum * v[((first + j) * Hkv + hk) * Dv + c];
                    }

                    exp[(t * Hq + h) * Dv + c] = (float)o;
                }
            }
        }

        Kit.AssertClose(exp, got, 2e-5, 2e-4);
    }

    [Fact]
    public void AttentionEmptySpanGivesZeros()
    {
        int Hq = 2;
        int D = 8;
        var tg = new TestGraph();
        var Tm = TestGraph.T;
        var qi = tg.InF("q", Tm, Hq, D);
        var ki = tg.InF("k", Tm, Hq, D);
        var vi = tg.InF("v", Tm, Hq, D);
        var si = tg.In("spans", DataType.I32, Tm, 2);
        tg.B.Output("o", tg.B.Emit1("Attention", [qi, ki, vi, si], Attributes.From(("scale", 1f))));
        using var m = Kit.Compile(tg.B.Build());
        Kit.Set(m, qi, Kit.Rand(3 * Hq * D, 1));
        Kit.Set(m, ki, Kit.Rand(3 * Hq * D, 2));
        Kit.Set(m, vi, Kit.Rand(3 * Hq * D, 3));
        Kit.Set(m, si, new[] { 0, 3, 1, 0, 0, 3 });
        var p = Kit.P(3);
        m.Run(p);
        var o = Kit.Out(m, "o", p);
        Assert.All(o.AsSpan(Hq * D, Hq * D).ToArray(), x => Assert.Equal(0f, x));
        Assert.Contains(o.AsSpan(0, Hq * D).ToArray(), x => x != 0);
    }

    [Theory]
    [InlineData("mean"), InlineData("sum"), InlineData("max"), InlineData("first"), InlineData("last")]
    public void SequencePool(string mode)
    {
        int D = 7;
        int[] spans = [0, 3, 3, 1, 4, 0, 4, 5];   // last two rows of x are not pooled; one empty span
        int T = 11;
        int B = spans.Length / 2;
        var x = Kit.Rand(T * D, 5);
        var tg = new TestGraph();
        var Tm = TestGraph.T;
        var Bm = Dim.Sym("R");
        var xi = tg.InF("x", Tm, D);
        var si = tg.In("spans", DataType.I32, Bm, 2);
        tg.B.Output("y", tg.B.Emit1("SequencePool", [xi, si], Attributes.From(("mode", mode))));
        using var m = Kit.Compile(tg.B.Build());
        Kit.Set(m, xi, x);
        Kit.Set(m, si, spans);
        var p = Kit.P(T);
        p.Symbols["R"] = B;
        m.Run(p);
        var exp = new float[B * D];
        for (int b = 0; b < B; b++)
        {
            int first = spans[b * 2];
            int cnt = spans[b * 2 + 1];
            for (int d = 0; d < D; d++)
            {
                if (cnt == 0)
                {
                    continue;
                }

                var col = Enumerable.Range(first, cnt).Select(r => x[r * D + d]).ToArray();
                exp[b * D + d] = mode switch { "mean" => col.Average(), "sum" => col.Sum(), "max" => col.Max(), "first" => col[0], _ => col[^1] };
            }
        }
        Kit.AssertClose(exp, Kit.Out(m, "y", p), 1e-5, 1e-5, mode);
    }
}
