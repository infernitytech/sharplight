using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

public class StatefulOpTests
{
    [Fact]
    public void GatedDeltaRuleCarriesStateAcrossCalls()
    {
        int T = 4;
        int Hk = 2;
        int Hv = 4;
        int Dk = 16;
        int Dv = 8;
        float scale = 0.25f;
        var q = Kit.Rand(T * Hk * Dk, 1);
        var k = Kit.Rand(T * Hk * Dk, 2);
        var v = Kit.Rand(T * Hv * Dv, 3);
        var g = Kit.Rand(T * Hv, 4).Select(x => -Math.Abs(x)).ToArray();
        var b = Kit.Rand(T * Hv, 5).Select(x => Math.Abs(x)).ToArray();
        var S = new float[Hv * Dv * Dk];
        var exp = Ref.Delta(q, k, v, g, b, S, T, Hk, Hv, Dk, Dv, scale);
        var once = GgmlCrossCheckTests.RunDelta(q, k, v, g, b, null!, T, Hk, Hv, Dk, Dv, scale, [4], out var s1);
        var single = GgmlCrossCheckTests.RunDelta(q, k, v, g, b, null!, T, Hk, Hv, Dk, Dv, scale, [1, 1, 1, 1], out var s2);
        var split = GgmlCrossCheckTests.RunDelta(q, k, v, g, b, null!, T, Hk, Hv, Dk, Dv, scale, [3, 1], out var s3);
        Kit.AssertClose(exp, once, 1e-5, 1e-4, "T=4");
        Kit.AssertClose(exp, single, 1e-5, 1e-4, "4xT=1");
        Kit.AssertClose(exp, split, 1e-5, 1e-4, "3+1");
        Kit.AssertClose(S, s1, 1e-5, 1e-4);
        Kit.AssertClose(S, s2, 1e-5, 1e-4);
        Kit.AssertClose(S, s3, 1e-5, 1e-4);
    }

    /// <summary>
    /// A 16-bit state is rounded after every token row: the outputs and the final state follow a reference that rounds the state
    /// after each token, and they do not depend on how the tokens are split into calls (a speculative verification run of
    /// several rows matches token-by-token decoding). The 16-bit state stays close to the f32 one.
    /// </summary>
    [Theory]
    [InlineData("bf16", 2e-2)]
    [InlineData("f16", 4e-3)]
    public void GatedDeltaRule16BitStateRoundsEveryRow(string type, double vsF32)
    {
        int T = 6;
        int Hk = 2;
        int Hv = 4;
        int Dk = 32;
        int Dv = 16;
        float scale = 1f / MathF.Sqrt(Dk);
        var stateType = type == "bf16" ? DataType.BF16 : DataType.F16;
        var q = Kit.Rand(T * Hk * Dk, 1);
        var k = Kit.Rand(T * Hk * Dk, 2, 0.3f);
        var v = Kit.Rand(T * Hv * Dv, 3);
        var g = Kit.Rand(T * Hv, 4).Select(x => -Math.Abs(x) * 0.2f).ToArray();
        var b = Kit.Rand(T * Hv, 5).Select(x => Math.Abs(x)).ToArray();

        var S = new float[Hv * Dv * Dk];
        var exp = new float[T * Hv * Dv];
        for (int t = 0; t < T; t++)
        {
            var o = Ref.Delta(q[(t * Hk * Dk)..((t + 1) * Hk * Dk)], k[(t * Hk * Dk)..((t + 1) * Hk * Dk)], v[(t * Hv * Dv)..((t + 1) * Hv * Dv)],
                g[(t * Hv)..((t + 1) * Hv)], b[(t * Hv)..((t + 1) * Hv)], S, 1, Hk, Hv, Dk, Dv, scale);
            o.CopyTo(exp, t * Hv * Dv);
            for (int i = 0; i < S.Length; i++)
            {
                S[i] = stateType == DataType.BF16 ? BFloat16.Round(S[i]) : (float)(Half)S[i];
            }
        }

        var once = GgmlCrossCheckTests.RunDelta(q, k, v, g, b, null!, T, Hk, Hv, Dk, Dv, scale, [T], out var s1, stateType);
        var single = GgmlCrossCheckTests.RunDelta(q, k, v, g, b, null!, T, Hk, Hv, Dk, Dv, scale, [1, 1, 1, 1, 1, 1], out var s2, stateType);
        var split = GgmlCrossCheckTests.RunDelta(q, k, v, g, b, null!, T, Hk, Hv, Dk, Dv, scale, [4, 2], out var s3, stateType);
        Kit.AssertClose(exp, once, 1e-3, 1e-2, $"{type} vs rounded reference");
        Kit.AssertClose(S, s1, 1e-3, 1e-2, $"{type} state vs rounded reference");
        Assert.Equal(once, single);
        Assert.Equal(once, split);
        Assert.Equal(s1, s2);
        Assert.Equal(s1, s3);

        var f32 = GgmlCrossCheckTests.RunDelta(q, k, v, g, b, null!, T, Hk, Hv, Dk, Dv, scale, [T], out _);
        Kit.AssertClose(f32, once, vsF32, vsF32 * 10, $"{type} vs f32 state");
    }

    [Fact]
    public void GatedDeltaRuleLargeHeadDimParallelRows()
    {
        int T = 3;
        int Hk = 1;
        int Hv = 3;
        int Dk = 128;
        int Dv = 128;
        float scale = 1f / MathF.Sqrt(Dk);
        var q = Kit.Rand(T * Hk * Dk, 1);
        var k = Kit.Rand(T * Hk * Dk, 2, 0.2f);
        var v = Kit.Rand(T * Hv * Dv, 3);
        var g = Kit.Rand(T * Hv, 4).Select(x => -Math.Abs(x)).ToArray();
        var b = Kit.Rand(T * Hv, 5).Select(x => Math.Abs(x)).ToArray();
        var S = new float[Hv * Dv * Dk];
        var exp = Ref.Delta(q, k, v, g, b, S, T, Hk, Hv, Dk, Dv, scale);
        var got = GgmlCrossCheckTests.RunDelta(q, k, v, g, b, null!, T, Hk, Hv, Dk, Dv, scale, [2, 1], out var st);
        Kit.AssertClose(exp, got, 1e-4, 1e-3);
        Kit.AssertClose(S, st, 1e-4, 1e-3);
    }

    /// <summary>
    /// Per-channel decay (Kimi delta attention), the additive rule and time-invariant gates (lightning attention), split over calls.
    /// A 16-bit state stays close to the f32 reference and, rounded after every row, gives the same outputs however the tokens are split.
    /// </summary>
    [Theory]
    [InlineData(true, false, false, 16, 8), InlineData(true, false, false, 32, 32), InlineData(false, true, true, 16, 8), InlineData(true, true, false, 24, 16),
     InlineData(false, false, true, 16, 16), InlineData(false, false, false, 16, 8),
     InlineData(true, false, false, 32, 32, "bf16"), InlineData(true, true, false, 24, 16, "f16"), InlineData(false, true, true, 16, 8, "bf16")]
    public void GatedDeltaRuleVariants(bool channel, bool additive, bool constantGates, int Dk, int Dv, string stateType = "f32")
    {
        int T = 5;
        int Hk = 2;
        int Hv = 4;
        float scale = 0.3f;
        var q = Kit.Rand(T * Hk * Dk, 1);
        var k = Kit.Rand(T * Hk * Dk, 2, 0.3f);
        var v = Kit.Rand(T * Hv * Dv, 3);
        int gRows = constantGates ? 1 : T;
        var g = Kit.Rand(gRows * Hv * (channel ? Dk : 1), 4).Select(x => -Math.Abs(x)).ToArray();
        var b = Kit.Rand(gRows * Hv, 5).Select(x => Math.Abs(x)).ToArray();
        var S = new float[Hv * Dv * Dk];
        var exp = Ref.DeltaVariant(q, k, v, g, b, S, T, Hk, Hv, Dk, Dv, scale, channel, additive, constantGates);

        var tg = new TestGraph();
        var qi = tg.InF("q", TestGraph.T, Hk, Dk);
        var ki = tg.InF("k", TestGraph.T, Hk, Dk);
        var vi = tg.InF("v", TestGraph.T, Hv, Dv);
        var gi = constantGates ? tg.WF("g", g, Hv) : channel ? tg.InF("g", TestGraph.T, Hv, Dk) : tg.InF("g", TestGraph.T, Hv);
        var bi = constantGates ? tg.WF("b", b, Hv) : tg.InF("b", TestGraph.T, Hv);
        var st = tg.State("ssm", DataType.Get(stateType), StateKind.Recurrent, Hv, Dv, Dk);
        var attributes = Attributes.From(("scale", scale), ("rule", additive ? "additive" : "delta"));
        tg.B.Output("o", tg.B.Emit("GatedDeltaRule", [qi, ki, vi, gi, bi, st], attributes, writes: [st])[0]);
        var graph = tg.B.Build();
        float[] Run(int[] chunks)
        {
            using var m = Kit.Compile(graph, maxTokens: 8);
            var got = new List<float>();
            int t0 = 0;
            int gw = Hv * (channel ? Dk : 1);
            foreach (int c in chunks)
            {
                Kit.Set(m, qi, q[(t0 * Hk * Dk)..((t0 + c) * Hk * Dk)]);
                Kit.Set(m, ki, k[(t0 * Hk * Dk)..((t0 + c) * Hk * Dk)]);
                Kit.Set(m, vi, v[(t0 * Hv * Dv)..((t0 + c) * Hv * Dv)]);
                if (!constantGates)
                {
                    Kit.Set(m, gi, g[(t0 * gw)..((t0 + c) * gw)]);
                    Kit.Set(m, bi, b[(t0 * Hv)..((t0 + c) * Hv)]);
                }

                var p = Kit.P(c);
                m.Run(p);
                got.AddRange(Kit.Out(m, "o", p));
                t0 += c;
            }

            return [.. got];
        }

        var split = Run([2, 1, 2]);
        string what = $"channel={channel} additive={additive} constant={constantGates} state={stateType}";
        if (stateType == "f32")
        {
            Kit.AssertClose(exp, split, 1e-5, 1e-4, what);
            return;
        }

        Kit.AssertClose(exp, split, 2e-2, 1e-1, what);
        Assert.Equal(split, Run([T]));
    }

    [Theory]
    [InlineData(20, 4, true), InlineData(20, 4, false), InlineData(600, 4, true), InlineData(33, 2, true), InlineData(16, 6, false)]
    public void CausalConvStateCarryOver(int C, int K, bool silu)
    {
        int T = 7;
        var x = Kit.Rand(T * C, 1);
        var w = Kit.Rand(C * K, 2);
        var tg = new TestGraph();
        var xin = tg.InF("x", TestGraph.T, C);
        var wv = tg.WF("w", w, C, K);
        var state = tg.State("cs", DataType.F32, StateKind.Recurrent, K - 1, C);
        tg.B.Output("y", tg.B.Emit("CausalConv1d", [xin, wv, state], Attributes.From(("activation", silu ? "silu" : "none")), writes: [state])[0]);
        var graph = tg.B.Build();
        var refState = new float[(K - 1) * C];
        var exp = Ref.Conv(x, T, C, w, K, refState, silu);
        foreach (var chunks in new[] { new[] { 7 }, [1, 1, 1, 1, 1, 1, 1], [2, 5], [1, 2, 4], [3, 3, 1] })
        {
            using var m = Kit.Compile(graph, maxTokens: 16);
            var got = new List<float>();
            int t0 = 0;
            foreach (int c in chunks)
            {
                Kit.Set(m, xin, x[(t0 * C)..((t0 + c) * C)]);
                var p = Kit.P(c);
                m.Run(p);
                got.AddRange(Kit.Out(m, "y", p));
                t0 += c;
            }
            Kit.AssertClose(exp, got.ToArray(), 1e-5, 1e-4, $"chunks {string.Join("+", chunks)}");
            // ResetState restarts from zero history
            m.ResetState();
            Kit.Set(m, xin, x[..(3 * C)]);
            var p3 = Kit.P(3);
            m.Run(p3);
            var again = Kit.Out(m, "y", p3);
            Kit.AssertClose(exp[..(3 * C)], again, 1e-5, 1e-4, "after reset");
        }
    }

    /// <summary>
    /// ModalScan (StripedHyena's long convolution as a recurrence, #1849) equals the causal convolution with the modal filter
    /// h[k] = Re Σₙ r[c,n]·p[c,n]^k (computed in float64), whatever the split of the tokens into calls; a reset restarts from zero.
    /// </summary>
    [Theory]
    [InlineData(5, 3), InlineData(130, 8), InlineData(64, 1)]
    public void ModalScanEqualsTheModalLongConvolution(int C, int N)
    {
        int T = 23;
        var x = Kit.Rand(T * C, 1);
        var poles = new float[C * N * 2];
        var residues = Kit.Rand(C * N * 2, 3);
        var rng = new Random(2);
        for (int i = 0; i < C * N; i++)
        {
            // |p| in [0.5, 0.98], any phase: decaying oscillations as in the Evo checkpoints.
            double magnitude = 0.5 + 0.48 * rng.NextDouble();
            double phase = (rng.NextDouble() * 2 - 1) * Math.PI;
            poles[2 * i] = (float)(magnitude * Math.Cos(phase));
            poles[2 * i + 1] = (float)(magnitude * Math.Sin(phase));
        }

        var expected = new float[T * C];
        for (int c = 0; c < C; c++)
        {
            for (int t = 0; t < T; t++)
            {
                double sum = 0;
                for (int k = 0; k <= t; k++)
                {
                    double h = 0;
                    for (int n = 0; n < N; n++)
                    {
                        var p = new System.Numerics.Complex(poles[(c * N + n) * 2], poles[(c * N + n) * 2 + 1]);
                        var r = new System.Numerics.Complex(residues[(c * N + n) * 2], residues[(c * N + n) * 2 + 1]);
                        h += (r * System.Numerics.Complex.Pow(p, k)).Real;
                    }

                    sum += h * x[(t - k) * C + c];
                }

                expected[t * C + c] = (float)sum;
            }
        }

        var tg = new TestGraph();
        var xin = tg.InF("x", TestGraph.T, C);
        var state = tg.State("ms", DataType.F32, StateKind.Recurrent, C, N, 2);
        tg.B.Output("y", tg.B.Emit("ModalScan", [xin, tg.WF("poles", poles, C, N, 2), tg.WF("residues", residues, C, N, 2), state], null, writes: [state])[0]);
        var graph = tg.B.Build();
        foreach (var chunks in new[] { new[] { 23 }, [1, 1, 1, 20], [7, 16], [11, 1, 11] })
        {
            using var m = Kit.Compile(graph, maxTokens: 32);
            var got = new List<float>();
            int t0 = 0;
            foreach (int n in chunks)
            {
                Kit.Set(m, xin, x[(t0 * C)..((t0 + n) * C)]);
                var p = Kit.P(n);
                m.Run(p);
                got.AddRange(Kit.Out(m, "y", p));
                t0 += n;
            }

            Kit.AssertClose(expected, got.ToArray(), 1e-4, 1e-4, $"chunks {string.Join("+", chunks)}");
            m.ResetState();
            Kit.Set(m, xin, x[..(4 * C)]);
            var p4 = Kit.P(4);
            m.Run(p4);
            Kit.AssertClose(expected[..(4 * C)], Kit.Out(m, "y", p4), 1e-4, 1e-4, "after reset");
        }
    }

    /// <summary>KV-cache attention across two Execute calls (n_past advancing), GQA, f16, f32 and q8_0 / q4_0 caches.</summary>
    [Theory]
    [InlineData("f16", 16, 16), InlineData("f32", 16, 16), InlineData("f16", 24, 32), InlineData("q8_0", 32, 32), InlineData("q4_0", 64, 32)]
    public void CachedAttentionAcrossCalls(string cacheType, int D, int Dv)
    {
        int Hq = 6;
        int Hkv = 2;
        int ctx = 40;
        float scale = 1f / MathF.Sqrt(D);
        int[] chunks = [5, 3, 1, 1];
        int total = chunks.Sum();
        var q = Kit.Rand(total * Hq * D, 1);
        var k = Kit.Rand(total * Hkv * D, 2);
        var v = Kit.Rand(total * Hkv * Dv, 3);
        var ct = DataType.Get(cacheType);
        var tg = new TestGraph();
        var T = TestGraph.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var vi = tg.InF("v", T, Hkv, Dv);
        var kc = tg.State("kc", ct, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", ct, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, Dv);
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        tg.B.Output("o", tg.B.CachedAttention(qi, kc, vc, scale));
        using var m = Kit.Compile(tg.B.Build(), maxTokens: 8, ctx: ctx);
        // reference keys/values rounded like the cache
        Func<float, float> rnd = cacheType == "f16" ? (x => (float)(Half)x) : (x => x);
        var kr = ct.IsQuantized ? QuantRoundTrip(k, cacheType) : k.Select(rnd).ToArray();
        var vr = ct.IsQuantized ? QuantRoundTrip(v, cacheType) : v.Select(rnd).ToArray();
        int past = 0;
        foreach (int c in chunks)
        {
            Kit.Set(m, qi, q[(past * Hq * D)..((past + c) * Hq * D)]);
            Kit.Set(m, ki, k[(past * Hkv * D)..((past + c) * Hkv * D)]);
            Kit.Set(m, vi, v[(past * Hkv * Dv)..((past + c) * Hkv * Dv)]);
            var p = Kit.P(c, past);
            m.Run(p);
            var got = Kit.Out(m, "o", p);
            var exp = Ref.Attention(q[(past * Hq * D)..((past + c) * Hq * D)], c, Hq, D, kr, vr, past + c, Hkv, Dv, scale, past, true);
            Kit.AssertClose(exp, got, 2e-5, 2e-4, $"past {past} T {c}");
            past += c;
        }
    }

    /// <summary>
    /// f8e4m3 caches with static per-tensor scales (#1975, <see cref="StateDefinition.KvScale"/>): the cache holds the E4M3 codes of
    /// k / k_scale and v / v_scale and attention reads k and v back, so values far past E4M3's ±448 (keys up to 1500, values up to 900)
    /// attend as their scaled round trip; with unit scales they would saturate.
    /// </summary>
    [Fact]
    public void CachedAttentionScaledFp8Cache()
    {
        int Hq = 4, Hkv = 2, D = 64, ctx = 40;
        const float KeyScale = 3.7f, ValueScale = 2.25f;
        float scale = 1f / MathF.Sqrt(D) / 400f;
        int[] chunks = [7, 1, 2];
        int total = chunks.Sum();
        var q = Kit.Rand(total * Hq * D, 1);
        var k = Kit.Rand(total * Hkv * D, 2, 1500f);
        var v = Kit.Rand(total * Hkv * D, 3, 900f);
        var tg = new TestGraph();
        var T = TestGraph.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var vi = tg.InF("v", T, Hkv, D);
        var kc = tg.State("kc", DataType.F8E4M3, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", DataType.F8E4M3, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        kc.State!.KvScale = KeyScale;
        vc.State!.KvScale = ValueScale;
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        tg.B.Output("o", tg.B.CachedAttention(qi, kc, vc, scale));
        using var m = Kit.Compile(tg.B.Build(), maxTokens: 8, ctx: ctx);
        float[] RoundTrip(float[] x, float s) => [.. x.Select(f => Fp8Codec.E4m3(Quant.FloatToE4m3(f * (1f / s))) * s)];
        var kr = RoundTrip(k, KeyScale);
        var vr = RoundTrip(v, ValueScale);
        Assert.True(kr.Max(MathF.Abs) > 448f * 2);   // the scales matter: unit-scale codes would saturate
        int past = 0;
        foreach (int c in chunks)
        {
            Kit.Set(m, qi, q[(past * Hq * D)..((past + c) * Hq * D)]);
            Kit.Set(m, ki, k[(past * Hkv * D)..((past + c) * Hkv * D)]);
            Kit.Set(m, vi, v[(past * Hkv * D)..((past + c) * Hkv * D)]);
            var p = Kit.P(c, past);
            m.Run(p);
            var got = Kit.Out(m, "o", p);
            var exp = Ref.Attention(q[(past * Hq * D)..((past + c) * Hq * D)], c, Hq, D, kr, vr, past + c, Hkv, D, scale, past, true);
            Kit.AssertClose(exp, got, 2e-3, 2e-4, $"past {past} T {c}");
            past += c;
        }
    }

    /// <summary>
    /// Long-context attention: a 300-token prefill (several key blocks, partial last block, GQA rows across lane groups),
    /// then decode and short chunks against hundreds of cached keys, which split the keys across tasks and merge them.
    /// </summary>
    [Theory]
    [InlineData("f16", 64, 64), InlineData("f32", 64, 64), InlineData("f16", 128, 128), InlineData("f32", 40, 24)]
    public void CachedAttentionLongContext(string cacheType, int D, int Dv)
    {
        int Hq = 8;
        int Hkv = 2;
        int ctx = 512;
        float scale = 1f / MathF.Sqrt(D);
        int[] chunks = [300, 1, 2, 1, 37, 3];
        int total = chunks.Sum();
        var q = Kit.Rand(total * Hq * D, 4, 2f);
        var k = Kit.Rand(total * Hkv * D, 5);
        var v = Kit.Rand(total * Hkv * Dv, 6);
        var ct = DataType.Get(cacheType);
        var tg = new TestGraph();
        var T = TestGraph.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var vi = tg.InF("v", T, Hkv, Dv);
        var kc = tg.State("kc", ct, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", ct, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, Dv);
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        tg.B.Output("o", tg.B.CachedAttention(qi, kc, vc, scale));
        using var m = Kit.Compile(tg.B.Build(), maxTokens: 300, ctx: ctx);
        Func<float, float> rnd = cacheType == "f16" ? (x => (float)(Half)x) : (x => x);
        var kr = k.Select(rnd).ToArray();
        var vr = v.Select(rnd).ToArray();
        int past = 0;
        foreach (int c in chunks)
        {
            Kit.Set(m, qi, q[(past * Hq * D)..((past + c) * Hq * D)]);
            Kit.Set(m, ki, k[(past * Hkv * D)..((past + c) * Hkv * D)]);
            Kit.Set(m, vi, v[(past * Hkv * Dv)..((past + c) * Hkv * Dv)]);
            var p = Kit.P(c, past);
            m.Run(p);
            var got = Kit.Out(m, "o", p);
            var exp = Ref.Attention(q[(past * Hq * D)..((past + c) * Hq * D)], c, Hq, D, kr, vr, past + c, Hkv, Dv, scale, past, true);
            Kit.AssertClose(exp, got, 2e-5, 2e-4, $"past {past} T {c}");
            past += c;
        }
    }

    /// <summary>
    /// Decode-sized passes (T = 1, 2) after a prompt, which run by key range over all KV heads (#369): GQA groups of 1 .. 7 (pairs and
    /// single heads in the score blocks), key counts that leave partial four-position blocks and several splits, with sinks and a window.
    /// </summary>
    [Theory]
    [InlineData("f16", 16, 8, 128, 509, 0, false), InlineData("f32", 16, 8, 64, 130, 0, false), InlineData("f16", 4, 4, 32, 1001, 0, false),
     InlineData("f32", 14, 2, 64, 77, 0, false), InlineData("f16", 12, 4, 48, 263, 0, false), InlineData("f32", 8, 2, 32, 3, 0, false),
     InlineData("f16", 8, 4, 32, 300, 37, true), InlineData("f32", 6, 2, 16, 150, 0, true)]
    public void CachedAttentionDecodeByPosition(string cacheType, int hq, int hkv, int d, int prefix, int window, bool withSinks)
    {
        int ctx = prefix + 16;
        float scale = 1f / MathF.Sqrt(d);
        int[] chunks = [prefix, 1, 2, 1, 1, 2, 1];
        int total = chunks.Sum();
        var q = Kit.Rand(total * hq * d, 14, 2f);
        var k = Kit.Rand(total * hkv * d, 15);
        var v = Kit.Rand(total * hkv * d, 16);
        float[]? sinks = withSinks ? Kit.Rand(hq, 17, 3f) : null;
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
        using var m = Kit.Compile(tg.B.Build(), maxTokens: prefix, ctx: ctx);
        Func<float, float> rnd = cacheType == "f16" ? (x => (float)(Half)x) : (x => x);
        var kr = k.Select(rnd).ToArray();
        var vr = v.Select(rnd).ToArray();
        int past = 0;
        foreach (int c in chunks)
        {
            Kit.Set(m, qi, q[(past * hq * d)..((past + c) * hq * d)]);
            Kit.Set(m, ki, k[(past * hkv * d)..((past + c) * hkv * d)]);
            Kit.Set(m, vi, v[(past * hkv * d)..((past + c) * hkv * d)]);
            var p = Kit.P(c, past);
            m.Run(p);
            var exp = Ref.Attention(q[(past * hq * d)..((past + c) * hq * d)], c, hq, d, kr, vr, past + c, hkv, d, scale, past, true, null, window, 0f, sinks);
            Kit.AssertClose(exp, Kit.Out(m, "o", p), 2e-5, 2e-4, $"{hq}/{hkv}x{d} window {window} past {past} T {c}");
            past += c;
        }
    }

    /// <summary>Rounds values through q8_0 / q4_0 blocks of 32 (f16 scale), like a quantized KV cache stores them.</summary>
    private static float[] QuantRoundTrip(float[] x, string format)
    {
        var r = new float[x.Length];
        for (int b = 0; b < x.Length; b += 32)
        {
            var blk = x.AsSpan(b, 32);
            if (format == "q8_0")
            {
                float amax = 0f;
                foreach (float f in blk)
                {
                    amax = MathF.Max(amax, MathF.Abs(f));
                }

                float d = amax / 127f;
                float inv = d != 0f ? 1f / d : 0f;
                float dh = (float)(Half)d;
                for (int i = 0; i < 32; i++)
                {
                    r[b + i] = MathF.Round(blk[i] * inv, MidpointRounding.AwayFromZero) * dh;
                }
            }
            else
            {
                float amax = 0f;
                float max = 0f;
                foreach (float f in blk)
                {
                    if (MathF.Abs(f) > amax)
                    {
                        amax = MathF.Abs(f);
                        max = f;
                    }
                }

                float d = max / -8f;
                float inv = d != 0f ? 1f / d : 0f;
                float dh = (float)(Half)d;
                for (int i = 0; i < 32; i++)
                {
                    r[b + i] = (Math.Min(15, (int)(blk[i] * inv + 8.5f)) - 8) * dh;
                }
            }
        }

        return r;
    }

    /// <summary>Sliding-window and soft-capped cached attention (Gemma 2/3) across calls.</summary>
    [Theory]
    [InlineData(4, 0f), InlineData(0, 20f), InlineData(5, 30f), InlineData(100, 0f)]
    public void CachedAttentionWindowAndSoftcap(int window, float softcap)
    {
        int Hq = 4;
        int Hkv = 2;
        int D = 16;
        int ctx = 40;
        float scale = 1f / MathF.Sqrt(D);
        int[] chunks = [6, 3, 1, 1];
        int total = chunks.Sum();
        var q = Kit.Rand(total * Hq * D, 1);
        var k = Kit.Rand(total * Hkv * D, 2);
        var v = Kit.Rand(total * Hkv * D, 3);
        for (int i = 0; i < q.Length; i++)
        {
            q[i] *= 4;   // large scores so that capping / windowing matter
        }

        var tg = new TestGraph();
        var T = TestGraph.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var vi = tg.InF("v", T, Hkv, D);
        var kc = tg.State("kc", DataType.F32, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", DataType.F32, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        var attrs = new List<(string, object)> { ("scale", scale), ("offset", "n_past") };
        if (window > 0)
        {
            attrs.Add(("window", window));
        }

        if (softcap > 0)
        {
            attrs.Add(("softcap", softcap));
        }

        tg.B.RuntimeScalar("n_past");
        tg.B.Output("o", tg.B.Emit1("CachedAttention", [qi, kc, vc], Attributes.From([.. attrs])));
        using var m = Kit.Compile(tg.B.Build(), maxTokens: 8, ctx: ctx);
        int past = 0;
        foreach (int c in chunks)
        {
            Kit.Set(m, qi, q[(past * Hq * D)..((past + c) * Hq * D)]);
            Kit.Set(m, ki, k[(past * Hkv * D)..((past + c) * Hkv * D)]);
            Kit.Set(m, vi, v[(past * Hkv * D)..((past + c) * Hkv * D)]);
            var p = Kit.P(c, past);
            m.Run(p);
            var exp = Ref.Attention(q[(past * Hq * D)..((past + c) * Hq * D)], c, Hq, D, k, v, past + c, Hkv, D, scale, past, true, null, window, softcap);
            Kit.AssertClose(exp, Kit.Out(m, "o", p), 2e-5, 2e-4, $"window {window} cap {softcap} past {past} T {c}");
            past += c;
        }
    }

    /// <summary>Attention sinks (a learned per-head logit that only joins the softmax denominator), with and without a sliding window, f16/f32 caches.</summary>
    [Theory]
    [InlineData("f32", 0), InlineData("f16", 0), InlineData("f32", 5), InlineData("f16", 9)]
    public void CachedAttentionSinks(string cacheType, int window)
    {
        int Hq = 4;
        int Hkv = 2;
        int D = 16;
        int ctx = 40;
        float scale = 1f / MathF.Sqrt(D);
        int[] chunks = [6, 3, 1, 1];
        int total = chunks.Sum();
        var q = Kit.Rand(total * Hq * D, 1);
        var k = Kit.Rand(total * Hkv * D, 2);
        var v = Kit.Rand(total * Hkv * D, 3);
        var sinks = new[] { 3.5f, -2f, 0.7f, 6f };
        var ct = DataType.Get(cacheType);
        var tg = new TestGraph();
        var T = TestGraph.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var vi = tg.InF("v", T, Hkv, D);
        var kc = tg.State("kc", ct, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", ct, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        var sk = tg.WF("sinks", sinks, Hq);
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        var attrs = new List<(string, object)> { ("scale", scale), ("offset", "n_past") };
        if (window > 0)
        {
            attrs.Add(("window", window));
        }

        tg.B.RuntimeScalar("n_past");
        attrs.Add(("sinks", true));
        tg.B.Output("o", tg.B.Emit1("CachedAttention", [qi, kc, vc, sk], Attributes.From([.. attrs])));
        using var m = Kit.Compile(tg.B.Build(), maxTokens: 8, ctx: ctx);
        Func<float, float> rnd = cacheType == "f16" ? (x => (float)(Half)x) : (x => x);
        var kr = k.Select(rnd).ToArray();
        var vr = v.Select(rnd).ToArray();
        int past = 0;
        foreach (int c in chunks)
        {
            Kit.Set(m, qi, q[(past * Hq * D)..((past + c) * Hq * D)]);
            Kit.Set(m, ki, k[(past * Hkv * D)..((past + c) * Hkv * D)]);
            Kit.Set(m, vi, v[(past * Hkv * D)..((past + c) * Hkv * D)]);
            var p = Kit.P(c, past);
            m.Run(p);
            var exp = Ref.Attention(q[(past * Hq * D)..((past + c) * Hq * D)], c, Hq, D, kr, vr, past + c, Hkv, D, scale, past, true, null, window, 0f, sinks);
            Kit.AssertClose(exp, Kit.Out(m, "o", p), 2e-5, 2e-4, $"sinks window {window} past {past} T {c}");
            past += c;
        }
    }

    /// <summary>
    /// Per-row attention sinks (sinks [T, Hq], one logit per query row and head; Inkling 2) together with the query-conditioned relative bias
    /// [T, Hq, E], with and without a sliding window, f16/f32 caches, against a direct computation.
    /// </summary>
    [Theory]
    [InlineData("f32", 0), InlineData("f16", 0), InlineData("f32", 5), InlineData("f16", 9)]
    public void CachedAttentionRowSinksAndRelativeBias(string cacheType, int window)
    {
        int Hq = 4;
        int Hkv = 2;
        int D = 16;
        int E = 7;
        int ctx = 40;
        float scale = 1f / MathF.Sqrt(D);
        int[] chunks = [6, 3, 1, 1, 8, 25];
        int total = chunks.Sum();
        var q = Kit.Rand(total * Hq * D, 1);
        var k = Kit.Rand(total * Hkv * D, 2);
        var v = Kit.Rand(total * Hkv * D, 3);
        var sinks = Kit.Rand(total * Hq, 4).Select(x => 4f * x).ToArray();
        var bias = Kit.Rand(total * Hq * E, 5).Select(x => 2f * x).ToArray();
        var ct = DataType.Get(cacheType);
        var tg = new TestGraph();
        var T = TestGraph.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var vi = tg.InF("v", T, Hkv, D);
        var si = tg.InF("sinks", T, Hq);
        var bi = tg.InF("bias", T, Hq, E);
        var kc = tg.State("kc", ct, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", ct, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        var attrs = new List<(string, object)> { ("scale", scale), ("offset", "n_past"), ("sinks", true), ("relative_bias", E) };
        if (window > 0)
        {
            attrs.Add(("window", window));
        }

        tg.B.RuntimeScalar("n_past");
        tg.B.Output("o", tg.B.Emit1("CachedAttention", [qi, kc, vc, si, bi], Attributes.From([.. attrs])));
        using var m = Kit.Compile(tg.B.Build(), maxTokens: 32, ctx: ctx + 32);
        Func<float, float> rnd = cacheType == "f16" ? (x => (float)(Half)x) : (x => x);
        var kr = k.Select(rnd).ToArray();
        var vr = v.Select(rnd).ToArray();
        int past = 0;
        foreach (int c in chunks)
        {
            Kit.Set(m, qi, q[(past * Hq * D)..((past + c) * Hq * D)]);
            Kit.Set(m, ki, k[(past * Hkv * D)..((past + c) * Hkv * D)]);
            Kit.Set(m, vi, v[(past * Hkv * D)..((past + c) * Hkv * D)]);
            Kit.Set(m, si, sinks[(past * Hq)..((past + c) * Hq)]);
            Kit.Set(m, bi, bias[(past * Hq * E)..((past + c) * Hq * E)]);
            var p = Kit.P(c, past);
            m.Run(p);
            var exp = new float[c * Hq * D];
            for (int t = 0; t < c; t++)
            {
                int position = past + t;
                for (int h = 0; h < Hq; h++)
                {
                    int hk = h / (Hq / Hkv);
                    int first = window > 0 ? Math.Max(0, position - window + 1) : 0;
                    var scores = new double[position + 1 - first];
                    double max = sinks[position * Hq + h];
                    for (int j = first; j <= position; j++)
                    {
                        double d = 0;
                        for (int i = 0; i < D; i++)
                        {
                            d += (double)q[(position * Hq + h) * D + i] * kr[(j * Hkv + hk) * D + i];
                        }

                        d *= scale;
                        if (position - j < E)
                        {
                            d += bias[(position * Hq + h) * E + position - j];
                        }

                        scores[j - first] = d;
                        max = Math.Max(max, d);
                    }

                    double sum = Math.Exp(sinks[position * Hq + h] - max);
                    for (int j = first; j <= position; j++)
                    {
                        sum += scores[j - first] = Math.Exp(scores[j - first] - max);
                    }

                    for (int i = 0; i < D; i++)
                    {
                        double acc = 0;
                        for (int j = first; j <= position; j++)
                        {
                            acc += scores[j - first] * vr[(j * Hkv + hk) * D + i];
                        }

                        exp[(t * Hq + h) * D + i] = (float)(acc / sum);
                    }
                }
            }

            Kit.AssertClose(exp, Kit.Out(m, "o", p), 2e-5, 2e-4, $"row sinks + relative bias window {window} past {past} T {c}");
            past += c;
        }
    }

    /// <summary>ALiBi: every score gets slope · (key position − query position) added, with and without a sliding window, f16/f32 caches.</summary>
    [Theory]
    [InlineData("f32", 0), InlineData("f16", 0), InlineData("f32", 5)]
    public void CachedAttentionAlibi(string cacheType, int window)
    {
        int Hq = 4;
        int Hkv = 2;
        int D = 16;
        int ctx = 40;
        float scale = 1f / MathF.Sqrt(D);
        int[] chunks = [6, 3, 1, 1];
        int total = chunks.Sum();
        var q = Kit.Rand(total * Hq * D, 1);
        var k = Kit.Rand(total * Hkv * D, 2);
        var v = Kit.Rand(total * Hkv * D, 3);
        var slopes = new[] { 0.5f, 0.25f, 0.125f, 0.0625f };
        var ct = DataType.Get(cacheType);
        var tg = new TestGraph();
        var T = TestGraph.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var vi = tg.InF("v", T, Hkv, D);
        var kc = tg.State("kc", ct, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", ct, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        var attrs = new List<(string, object)> { ("scale", scale), ("offset", "n_past"), ("alibi_slopes", slopes) };
        if (window > 0)
        {
            attrs.Add(("window", window));
        }

        tg.B.RuntimeScalar("n_past");
        tg.B.Output("o", tg.B.Emit1("CachedAttention", [qi, kc, vc], Attributes.From([.. attrs])));
        using var m = Kit.Compile(tg.B.Build(), maxTokens: 8, ctx: ctx);
        Func<float, float> rnd = cacheType == "f16" ? (x => (float)(Half)x) : (x => x);
        var kr = k.Select(rnd).ToArray();
        var vr = v.Select(rnd).ToArray();
        int past = 0;
        foreach (int c in chunks)
        {
            Kit.Set(m, qi, q[(past * Hq * D)..((past + c) * Hq * D)]);
            Kit.Set(m, ki, k[(past * Hkv * D)..((past + c) * Hkv * D)]);
            Kit.Set(m, vi, v[(past * Hkv * D)..((past + c) * Hkv * D)]);
            var p = Kit.P(c, past);
            m.Run(p);
            var exp = Ref.Attention(q[(past * Hq * D)..((past + c) * Hq * D)], c, Hq, D, kr, vr, past + c, Hkv, D, scale, past, true, null, window, 0f, null, slopes);
            Kit.AssertClose(exp, Kit.Out(m, "o", p), 2e-5, 2e-4, $"alibi window {window} past {past} T {c}");
            past += c;
        }
    }

    [Fact]
    public void CacheOverflowThrowsAndResetStateClears()
    {
        int Hq = 2;
        int Hkv = 1;
        int D = 8;
        int ctx = 4;
        var tg = new TestGraph();
        var T = TestGraph.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var vi = tg.InF("v", T, Hkv, D);
        var kc = tg.State("kc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", DataType.F16, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        tg.B.Output("o", tg.B.CachedAttention(qi, kc, vc, 0.3f));
        using var m = Kit.Compile(tg.B.Build(), maxTokens: 8, ctx: ctx);
        Kit.Set(m, qi, Kit.Rand(3 * Hq * D, 1));
        Kit.Set(m, ki, Kit.Rand(3 * D, 2));
        Kit.Set(m, vi, Kit.Rand(3 * D, 3));
        m.Run(Kit.P(3, 0));
        Assert.Throws<InvalidOperationException>(() => m.Run(Kit.P(3, 3)));
        var first = Kit.Out(m, "o", Kit.P(3));
        m.ResetState();
        var p = Kit.P(3, 0);
        m.Run(p);
        Kit.AssertClose(first, Kit.Out(m, "o", p), 0, 0);
    }

    [Theory, InlineData(true, false), InlineData(false, false), InlineData(true, true)]
    public void PlainAttention(bool causal, bool useMask)
    {
        int T = 6;
        int S = 6;
        int Hq = 4;
        int Hkv = 2;
        int D = 16;
        int Dv = 8;
        float scale = 0.2f;
        var q = Kit.Rand(T * Hq * D, 1);
        var k = Kit.Rand(S * Hkv * D, 2);
        var v = Kit.Rand(S * Hkv * Dv, 3);
        var mask = Kit.Rand(T * S, 4);
        var tg = new TestGraph();
        var Tm = TestGraph.T;
        var qi = tg.InF("q", Tm, Hq, D);
        var ki = tg.InF("k", Tm, Hkv, D);
        var vi = tg.InF("v", Tm, Hkv, Dv);
        var mi = tg.InF("mask", Tm, S);
        var ins = useMask ? new[] { qi, ki, vi, mi } : [qi, ki, vi];
        tg.B.Output("o", tg.B.Emit1("Attention", ins, Attributes.From(("scale", scale), ("causal", causal))));
        using var m = Kit.Compile(tg.B.Build());
        Kit.Set(m, qi, q);
        Kit.Set(m, ki, k);
        Kit.Set(m, vi, v);
        Kit.Set(m, mi, mask);
        var p = Kit.P(T);
        m.Run(p);
        var exp = Ref.Attention(q, T, Hq, D, k, v, S, Hkv, Dv, scale, 0, causal, useMask ? mask : null);
        Kit.AssertClose(exp, Kit.Out(m, "o", p), 2e-5, 2e-4);
    }

    /// <summary>
    /// The tiled kernel on key counts that end in a partial 32-key block (run only up to the next multiple of 8 keys, #289) and
    /// value widths that take the 16-column and 8-column passes (ViT: 197 rows, head size 64). #303: head sizes that are not a
    /// multiple of the by-lane kernels' four elements per load, and groups of 7 heads (Qwen2.5-0.5B) whose eighth lane is unused, in
    /// causal passes where most key blocks skip the range masks.
    /// </summary>
    [Theory]
    [InlineData(5, 64, false, false, 64, 4), InlineData(37, 24, false, true, 64, 4), InlineData(197, 64, false, false, 64, 4), InlineData(197, 64, true, false, 64, 4), InlineData(50, 40, true, true, 64, 4)]
    [InlineData(45, 16, true, false, 38, 4), InlineData(33, 8, false, true, 13, 4), InlineData(100, 64, true, false, 64, 14), InlineData(70, 128, true, true, 128, 14)]
    public void TiledAttentionOnPartialKeyBlocks(int t, int dv, bool causal, bool useMask, int d, int hq)
    {
        int hkv = 2;
        float scale = 0.125f;
        var q = Kit.Rand(t * hq * d, 11);
        var k = Kit.Rand(t * hkv * d, 12);
        var v = Kit.Rand(t * hkv * dv, 13);
        var mask = Kit.Rand(t * t, 14);
        var tg = new TestGraph();
        var tm = TestGraph.T;
        var qi = tg.InF("q", tm, hq, d);
        var ki = tg.InF("k", tm, hkv, d);
        var vi = tg.InF("v", tm, hkv, dv);
        var mi = tg.InF("mask", tm, t);
        var ins = useMask ? new[] { qi, ki, vi, mi } : [qi, ki, vi];
        tg.B.Output("o", tg.B.Emit1("Attention", ins, Attributes.From(("scale", scale), ("causal", causal))));
        using var m = Kit.Compile(tg.B.Build(), maxTokens: t);
        Kit.Set(m, qi, q);
        Kit.Set(m, ki, k);
        Kit.Set(m, vi, v);
        Kit.Set(m, mi, mask);
        var p = Kit.P(t);
        m.Run(p);
        var exp = Ref.Attention(q, t, hq, d, k, v, t, hkv, dv, scale, 0, causal, useMask ? mask : null);
        Kit.AssertClose(exp, Kit.Out(m, "o", p), 2e-5, 2e-4);
    }

    /// <summary>
    /// Tasks of two lane groups (32 query rows, AVX-512, #331) against one group: both match the reference, and bit for bit each other
    /// unless the task count makes the keys split (other running sums). Last tasks with one used group, groups of 7 heads, masks, causal and
    /// packed passes; head and value widths that are not multiples of 16. Other tiers run one group either way.
    /// </summary>
    [Theory]
    [InlineData(400, 64, false, false, 64, 8, 8, false), InlineData(400, 40, true, false, 38, 8, 8, false), InlineData(409, 64, true, true, 64, 14, 2, false)]
    [InlineData(400, 24, false, true, 48, 8, 8, false), InlineData(390, 64, false, false, 64, 8, 8, true), InlineData(390, 64, true, false, 64, 4, 4, true)]
    [InlineData(37, 24, true, false, 64, 4, 2, false), InlineData(5, 64, false, false, 64, 40, 2, false), InlineData(3, 16, false, false, 32, 4, 1, false)]
    public void TiledAttentionLaneGroups(int t, int dv, bool causal, bool useMask, int d, int hq, int hkv, bool packed)
    {
        float scale = 0.125f;
        var q = Kit.Rand(t * hq * d, 11);
        var k = Kit.Rand(t * hkv * d, 12);
        var v = Kit.Rand(t * hkv * dv, 13);
        var mask = Kit.Rand(t * t, 14);
        int half = packed ? t / 2 : t;   // two packed sequences
        var spans = new int[2 * t];
        for (int i = 0; i < t; i++)
        {
            spans[2 * i] = i < half ? 0 : half;
            spans[2 * i + 1] = half;
        }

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
        else
        {
            Kit.Set(m, mi, mask);
        }

        var p = Kit.P(t);
        int before = AttentionOp.LaneGroups;
        float[][] got = new float[2][];
        try
        {
            for (int groups = 1; groups <= 2; groups++)
            {
                AttentionOp.LaneGroups = groups;
                m.Run(p);
                got[groups - 1] = Kit.Out(m, "o", p);
            }
        }
        finally
        {
            AttentionOp.LaneGroups = before;
        }

        for (int s = 0; s < t; s += half)
        {
            var exp = Ref.Attention(q[(s * hq * d)..((s + half) * hq * d)], half, hq, d, k[(s * hkv * d)..((s + half) * hkv * d)],
                v[(s * hkv * dv)..((s + half) * hkv * dv)], half, hkv, dv, scale, 0, causal, useMask ? mask : null);
            Kit.AssertClose(exp, got[0][(s * hq * dv)..((s + half) * hq * dv)], 2e-5, 2e-4);
            Kit.AssertClose(exp, got[1][(s * hq * dv)..((s + half) * hq * dv)], 2e-5, 2e-4);
        }

        int tokens = Math.Max(1, 2 * FloatLanes512.Count / (hq / hkv));
        bool split = hkv * ((t + tokens - 1) / tokens) < 2 * CpuParallel.Threads;
        if (!split && !packed)
        {
            Assert.Equal(got[0], got[1]);
        }
    }
}
