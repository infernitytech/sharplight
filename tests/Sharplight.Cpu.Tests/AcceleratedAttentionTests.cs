using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// Prompt attention on Apple's Accelerate (#1887, <c>AttentionOp.Accelerate.cs</c>): S = Q·Kᵀ and O = P·V as cblas products with a two-pass
/// softmax between them. Not bit-identical to the tiled kernel (online softmax), so each case compiles once with the path and once without and
/// checks both against the naive reference: plain, causal, masked, GQA and packed passes, the batched form (ViT-like 197-row sequences, key
/// bias and per-query masks), and cached prefills (f32 / f16 caches, a second chunk after a past, sliding window, sinks). Skipped where
/// Accelerate is off. In the non-parallel collection because it sets <see cref="AttentionOp.AccelerateAllowed"/>.
/// </summary>
[Collection(CpuThreadsCollection.Name)]
public class AcceleratedAttentionTests
{
    /// <summary>
    /// Runs <paramref name="run"/> without and with the Accelerate path; returns (tiled, accelerated) and checks the path ran (or, with
    /// <paramref name="expectAccelerate"/> false, that it did not).
    /// </summary>
    private static (float[] Tiled, float[] Accelerated) Twice(Func<float[]> run, bool expectAccelerate = true)
    {
        Assert.SkipUnless(AppleBlas.Enabled, "Accelerate GEMM path is off on this host");
        int minRows = AttentionOp.AccelerateMinRows;
        try
        {
            AttentionOp.AccelerateMinRows = 64;
            AttentionOp.AccelerateAllowed = false;
            float[] tiled;
            try
            {
                long before = AttentionOp.AcceleratePasses;
                tiled = run();
                Assert.Equal(before, AttentionOp.AcceleratePasses);
            }
            finally
            {
                AttentionOp.AccelerateAllowed = true;
            }

            long passes = AttentionOp.AcceleratePasses;
            var accelerated = run();
            if (expectAccelerate)
            {
                Assert.True(AttentionOp.AcceleratePasses > passes, "the attention did not take Accelerate");
            }
            else
            {
                Assert.Equal(passes, AttentionOp.AcceleratePasses);
            }

            return (tiled, accelerated);
        }
        finally
        {
            AttentionOp.AccelerateMinRows = minRows;
        }
    }

    [Theory]
    [InlineData(197, 64, 64, 12, 12, false, false, false)]
    [InlineData(400, 64, 64, 8, 8, true, false, false)]
    [InlineData(409, 64, 64, 14, 2, true, true, false)]
    [InlineData(300, 40, 24, 8, 8, false, true, false)]
    [InlineData(390, 64, 64, 4, 4, true, false, true)]
    [InlineData(390, 64, 64, 8, 2, false, false, true)]
    [InlineData(1100, 128, 128, 4, 1, true, false, false)]
    public void Plain_passes_match_the_reference(int t, int d, int dv, int hq, int hkv, bool causal, bool useMask, bool packed)
    {
        float scale = 1f / MathF.Sqrt(d);
        var q = Kit.Rand(t * hq * d, 11, 2f);
        var k = Kit.Rand(t * hkv * d, 12);
        var v = Kit.Rand(t * hkv * dv, 13);
        var mask = Enumerable.Range(0, t * t).Select(i => i % 11 == 5 && i % t != 0 ? float.NegativeInfinity : 0.1f * (i % 7)).ToArray();
        int half = packed ? t / 2 : t;
        var spans = new int[2 * t];
        for (int i = 0; i < t; i++)
        {
            spans[2 * i] = i < half ? 0 : half;
            spans[2 * i + 1] = i < half ? half : t - half;
        }

        var (tiled, accelerated) = Twice(() =>
        {
            var tg = new TestGraph();
            var tm = TestGraph.T;
            var qi = tg.InF("q", tm, hq, d);
            var ki = tg.InF("k", tm, hkv, d);
            var vi = tg.InF("v", tm, hkv, dv);
            var mi = packed ? tg.In("spans", DataType.I32, tm, 2) : tg.InF("mask", tm, t);
            var ins = useMask || packed ? new[] { qi, ki, vi, mi } : [qi, ki, vi];
            tg.B.Output("o", tg.B.Emit1("Attention", ins, Attributes.From(("scale", scale), ("causal", causal))));
            using var m = Kit.Compile(tg.B.Build(), maxTokens: t);
            Kit.Set(m, qi, q);
            Kit.Set(m, ki, k);
            Kit.Set(m, vi, v);
            if (packed)
            {
                Kit.Set(m, mi, spans);
            }
            else if (useMask)
            {
                Kit.Set(m, mi, mask);
            }

            var p = Kit.P(t);
            m.Run(p);
            return Kit.Out(m, "o", p);
        });

        for (int s = 0; s < t; s += half)
        {
            int n = Math.Min(half, t - s);
            var exp = Ref.Attention(q[(s * hq * d)..((s + n) * hq * d)], n, hq, d, k[(s * hkv * d)..((s + n) * hkv * d)],
                v[(s * hkv * dv)..((s + n) * hkv * dv)], n, hkv, dv, scale, 0, causal, useMask ? mask : null);
            Kit.AssertClose(exp, tiled[(s * hq * dv)..((s + n) * hq * dv)], 2e-5, 2e-4, "tiled");
            Kit.AssertClose(exp, accelerated[(s * hq * dv)..((s + n) * hq * dv)], 2e-5, 2e-4, "accelerate");
        }
    }

    /// <summary>
    /// Packed sequences of the given lengths (spans): the path splits its tasks at the sequence boundaries; mostly long sequences (at least
    /// the 64 minimum rows here, short ones as their own tasks) take it, packed batches of short sequences stay on the tiled kernel.
    /// </summary>
    [Theory]
    [InlineData("200,150,90", false, true)]
    [InlineData("400,16,1,16,30", true, true)]
    [InlineData("300,8,8,8,8,8,8", false, true)]
    [InlineData("32,32,32,32,32,32,32,32", false, false)]
    [InlineData("64,16,16,16,16,16,16", true, false)]
    public void Packed_sequences_match_the_reference(string lengths, bool causal, bool expectAccelerate)
    {
        const int hq = 6, hkv = 2, d = 64;
        var sizes = lengths.Split(',').Select(int.Parse).ToArray();
        int t = sizes.Sum();
        float scale = 1f / MathF.Sqrt(d);
        var q = Kit.Rand(t * hq * d, 21, 2f);
        var k = Kit.Rand(t * hkv * d, 22);
        var v = Kit.Rand(t * hkv * d, 23);
        var spans = new int[2 * t];
        for (int i = 0, first = 0; i < sizes.Length; first += sizes[i], i++)
        {
            for (int r = first; r < first + sizes[i]; r++)
            {
                spans[2 * r] = first;
                spans[2 * r + 1] = sizes[i];
            }
        }

        var (tiled, accelerated) = Twice(() =>
        {
            var tg = new TestGraph();
            var tm = TestGraph.T;
            var qi = tg.InF("q", tm, hq, d);
            var ki = tg.InF("k", tm, hkv, d);
            var vi = tg.InF("v", tm, hkv, d);
            var si = tg.In("spans", DataType.I32, tm, 2);
            tg.B.Output("o", tg.B.Emit1("Attention", [qi, ki, vi, si], Attributes.From(("scale", scale), ("causal", causal))));
            using var m = Kit.Compile(tg.B.Build(), maxTokens: t);
            Kit.Set(m, qi, q);
            Kit.Set(m, ki, k);
            Kit.Set(m, vi, v);
            Kit.Set(m, si, spans);
            var p = Kit.P(t);
            m.Run(p);
            return Kit.Out(m, "o", p);
        }, expectAccelerate);

        for (int i = 0, s = 0; i < sizes.Length; s += sizes[i], i++)
        {
            int n = sizes[i];
            var exp = Ref.Attention(q[(s * hq * d)..((s + n) * hq * d)], n, hq, d, k[(s * hkv * d)..((s + n) * hkv * d)],
                v[(s * hkv * d)..((s + n) * hkv * d)], n, hkv, d, scale, 0, causal, null);
            Kit.AssertClose(exp, tiled[(s * hq * d)..((s + n) * hq * d)], 2e-5, 2e-4, "tiled");
            Kit.AssertClose(exp, accelerated[(s * hq * d)..((s + n) * hq * d)], 2e-5, 2e-4, "accelerate");
        }
    }

    /// <summary>mask: 0 none, 1 one bias per key row, 3 a [batch · rows, keys] mask per query of its own sequence's keys.</summary>
    [Theory]
    [InlineData(3, 197, 6, 64, 0)]
    [InlineData(2, 197, 4, 64, 1)]
    [InlineData(2, 150, 3, 32, 3)]
    public void Batched_sequences_match_the_reference(int batch, int rows, int heads, int d, int mask)
    {
        float scale = 0.125f;
        int t = batch * rows;
        var q = Kit.Rand(t * heads * d, 1, 2f);
        var k = Kit.Rand(t * heads * d, 2);
        var v = Kit.Rand(t * heads * d, 3);
        float[]? maskData = mask switch
        {
            1 => [.. Enumerable.Range(0, t).Select(j => j % 4 == 3 ? -10000f : 0.2f * (j % 3))],
            3 => [.. Enumerable.Range(0, t * rows).Select(i => 0.1f * (i % 5) - (i % 7 == 0 ? 50f : 0f))],
            _ => null,
        };
        var (tiled, accelerated) = Twice(() =>
        {
            var tg = new TestGraph();
            var qi = tg.InF("q", TestGraph.T, heads, d);
            var ki = tg.InF("k", Dim.Of(t), heads, d);
            var vi = tg.InF("v", Dim.Of(t), heads, d);
            Value[] operands = [qi, ki, vi];
            Value? mi = null;
            if (maskData is not null)
            {
                mi = mask == 1 ? tg.InF("mask", Dim.Of(t)) : tg.InF("mask", TestGraph.T, Dim.Of(rows));
                operands = [.. operands, mi];
            }

            var attributes = Attributes.From(("scale", scale), (BatchedAttention.RowsAttribute, (long)rows), (BatchedAttention.KeysAttribute, (long)rows));
            tg.B.Output("o", tg.B.Emit1("Attention", operands, attributes));
            using var m = Kit.Compile(tg.B.Build(), maxTokens: t);
            Kit.Set(m, qi, q);
            Kit.Set(m, ki, k);
            Kit.Set(m, vi, v);
            if (mi is not null)
            {
                Kit.Set(m, mi, maskData!);
            }

            var p = Kit.P(t);
            m.Run(p);
            return Kit.Out(m, "o", p);
        });

        int stride = rows * heads * d;
        for (int b = 0; b < batch; b++)
        {
            float[]? sequenceMask = mask switch
            {
                1 => [.. Enumerable.Range(0, rows * rows).Select(i => maskData![b * rows + i % rows])],
                3 => maskData![(b * rows * rows)..((b + 1) * rows * rows)],
                _ => null,
            };
            var exp = Ref.Attention(q[(b * stride)..((b + 1) * stride)], rows, heads, d, k[(b * stride)..((b + 1) * stride)],
                v[(b * stride)..((b + 1) * stride)], rows, heads, d, scale, 0, causal: false, mask: sequenceMask);
            Kit.AssertClose(exp, tiled[(b * stride)..((b + 1) * stride)], 2e-5, 2e-4, "tiled");
            Kit.AssertClose(exp, accelerated[(b * stride)..((b + 1) * stride)], 2e-5, 2e-4, "accelerate");
        }
    }

    /// <summary>Causal prefills into a KV cache: a first chunk, then a second one after it (past &gt; 0), with a window and sinks.</summary>
    [Theory]
    [InlineData("f32", 16, 8, 64, 0, false)]
    [InlineData("f16", 16, 8, 128, 0, false)]
    [InlineData("f16", 14, 2, 64, 100, true)]
    [InlineData("f32", 8, 4, 32, 0, true)]
    public void Cached_prefills_match_the_reference(string cacheType, int hq, int hkv, int d, int window, bool withSinks)
    {
        int[] chunks = [300, 200];
        int total = chunks.Sum();
        int ctx = total + 16;
        float scale = 1f / MathF.Sqrt(d);
        var q = Kit.Rand(total * hq * d, 14, 2f);
        var k = Kit.Rand(total * hkv * d, 15);
        var v = Kit.Rand(total * hkv * d, 16);
        float[]? sinks = withSinks ? Kit.Rand(hq, 17, 3f) : null;
        Func<float, float> rnd = cacheType == "f16" ? (x => (float)(Half)x) : (x => x);
        var kr = k.Select(rnd).ToArray();
        var vr = v.Select(rnd).ToArray();
        var (tiled, accelerated) = Twice(() =>
        {
            var ct = DataType.Get(cacheType);
            var tg = new TestGraph();
            var T = TestGraph.T;
            var qi = tg.InF("q", T, hq, d);
            var ki = tg.InF("k", T, hkv, d);
            var vi = tg.InF("v", T, hkv, d);
            var kc = tg.State("kc", ct, StateKind.KeyCache, Dim.Sym("ctx"), hkv, d);
            var vc = tg.State("vc", ct, StateKind.ValueCache, Dim.Sym("ctx"), hkv, d);
            tg.B.CacheWrite(kc, ki);
            tg.B.CacheWrite(vc, vi);
            var attrs = new List<(string, object)> { ("scale", scale), ("offset", "n_past") };
            if (window > 0)
            {
                attrs.Add(("window", window));
            }

            tg.B.RuntimeScalar("n_past");
            var inputs = new List<Value> { qi, kc, vc };
            if (sinks is not null)
            {
                attrs.Add(("sinks", true));
                inputs.Add(tg.WF("sinks", sinks, hq));
            }

            tg.B.Output("o", tg.B.Emit1("CachedAttention", [.. inputs], Attributes.From([.. attrs])));
            using var m = Kit.Compile(tg.B.Build(), maxTokens: chunks.Max(), ctx: ctx);
            var outputs = new List<float>();
            int past = 0;
            foreach (int c in chunks)
            {
                Kit.Set(m, qi, q[(past * hq * d)..((past + c) * hq * d)]);
                Kit.Set(m, ki, k[(past * hkv * d)..((past + c) * hkv * d)]);
                Kit.Set(m, vi, v[(past * hkv * d)..((past + c) * hkv * d)]);
                var p = Kit.P(c, past);
                m.Run(p);
                outputs.AddRange(Kit.Out(m, "o", p));
                past += c;
            }

            return [.. outputs];
        });

        int at = 0;
        int done = 0;
        foreach (int c in chunks)
        {
            var exp = Ref.Attention(q[(done * hq * d)..((done + c) * hq * d)], c, hq, d, kr, vr, done + c, hkv, d, scale, done, true, null, window, 0f, sinks);
            Kit.AssertClose(exp, tiled[at..(at + exp.Length)], 2e-5, 2e-4, $"tiled past {done}");
            Kit.AssertClose(exp, accelerated[at..(at + exp.Length)], 2e-5, 2e-4, $"accelerate past {done}");
            at += exp.Length;
            done += c;
        }
    }
}
