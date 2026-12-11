using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// <see cref="Runtime.CompileOptions.RowInvariantRows"/>: a step of up to that many activation rows must compute every row
/// bit-identically to a step of that row alone, as speculative verification needs (its rows must reproduce plain decoding).
/// Matmuls over every weight format family (f32 matvec formats, the IQ codebook formats, the integer-dot formats whose single rows take the f32 matvec
/// or the integer-dot matvec, block FP8) and widths that put few-row batches on the int-dot matvec or the skinny GEMM,
/// single, as fused gate / up pairs and as projections sharing x (q / k / v), and expert-indexed (MoE) matmuls; steps of 2-4 or 2-8 rows against single-row steps over the same rows.
/// The f32 matvec writes its sums as an explicit chain of fused multiply-adds, so its variants agree by construction; plain compiles too
/// (#284: their single rows below K = 1024, on CUDA also those with one output row per workgroup, took the compiler's contraction). So does
/// the integer-dot matvec of the formats whose single rows take it (<c>MQ_FMA_CHAIN</c> in <c>mmvq.slang</c>); left
/// to the driver, its variants that split K over several subgroups contracted differently (q4_k / q5_k [2048→48], q6_k
/// [5120→1024]); and the RTX 4090's Vulkan driver contracted even the plain single-row expression differently from the explicit
/// form, so SPIR-V plain compiles take <c>MQ_FMA_CHAIN</c> too (#102).
/// </summary>
public sealed class RowInvarianceTests
{
    public static IEnumerable<object[]> Cases()
    {
        foreach (var fmt in new[] { "f32", "f16", "bf16", "q8_0", "q4_k", "q5_k", "q6_k", "f8e4m3_b128", "iq1_s", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq4_nl", "iq4_xs", "q4_0", "q5_0", "mxfp4", "nvfp4", "nvfp4_gs" })
        {
            foreach (var (k, n) in new[] { (1024, 4096), (512, 1024), (2048, 48), (5120, 1101), (16, 64), (64, 4), (128, 256), (256, 64), (768, 128) })
            {
                if (k % DataType.Get(fmt).BlockSize == 0)
                {
                    yield return [fmt, k, n];
                }
            }
        }
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatMul(string fmt, int k, int n)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, k);
        tg.B.Output("y", tg.B.MatMul(x, tg.RandW("w", DataType.Get(fmt), 0.1f, n, k)));
        Check(tg, x, k, againstPlain: true, rows: 8);
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void DualMatMul(string fmt, int k, int n)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, k);
        var g = tg.B.MatMul(x, tg.RandW("wg", DataType.Get(fmt), 0.1f, n, k));
        var u = tg.B.MatMul(x, tg.RandW("wu", DataType.Get(fmt), 0.1f, n, k));
        tg.B.Output("y", tg.B.Mul(tg.B.Silu(g), u));
        Check(tg, x, k, againstPlain: true, rows: 8);
    }

    /// <summary>
    /// Gate / up and the down projection reading their product: at one row the dual int-dot matvec writes the q8_1 row of the product
    /// (mmvq.slang <c>MQ_Y8</c>, #1173), at more rows quantize_q8_1 does; the bytes, and so the down projection's rows, must be the same.
    /// </summary>
    [Theory]
    [InlineData("q8_0", 1024, 4096)]
    [InlineData("q4_k", 1024, 4096)]
    [InlineData("q5_k", 2048, 1024)]
    [InlineData("q6_k", 1024, 2816)]
    [InlineData("q4_0", 512, 1024)]
    [InlineData("iq4_xs", 1024, 4096)]
    public void GateUpDownMatMul(string fmt, int k, int n)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, k);
        var g = tg.B.MatMul(x, tg.RandW("wg", DataType.Get(fmt), 0.1f, n, k));
        var u = tg.B.MatMul(x, tg.RandW("wu", DataType.Get(fmt), 0.1f, n, k));
        tg.B.Output("y", tg.B.MatMul(tg.B.Mul(tg.B.Silu(g), u), tg.RandW("wd", DataType.Get(fmt), 0.1f, k, n)));
        Check(tg, x, k, againstPlain: true, rows: 4);
    }

    /// <summary>Shapes for <see cref="SharedInputMatMul"/>: K and the widths of two or three projections of one x.</summary>
    public static IEnumerable<object[]> SharedInputCases()
    {
        foreach (var fmt in new[] { "f32", "f16", "bf16", "q4_0", "q4_k", "q8_0", "f8e4m3_b128", "nvfp4", "nvfp4_gs", "iq2_xxs", "iq3_s" })
        {
            foreach (var (k, widths) in new[] { (5120, "4096,1024,1024"), (2048, "2048,1101"), (1024, "1024,512,256"), (5120, "10240,6144") })
            {
                yield return [fmt, k, widths];
            }
        }
    }

    /// <summary>
    /// Projections sharing x (q / k / v), which single rows and the row-invariant buckets run as one multi-output split-K matvec
    /// (<c>matvec_sk_multi</c>, #156): each member's rows of 2-8-row steps equal its single-row steps, with members at 8 and at
    /// 1-2 rows per workgroup and a last member whose width is not a multiple of the rows per workgroup. The default merges up to 2 rows; run it
    /// with <c>SHARPLIGHT_MULTI_MATVEC_MAX_ROWS=8</c> too to cover the 4- and 8-column kernels.
    /// </summary>
    [Theory]
    [MemberData(nameof(SharedInputCases))]
    public void SharedInputMatMul(string fmt, int k, string widths)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, k);
        int[] n = [.. widths.Split(',').Select(int.Parse)];
        for (int i = 0; i < n.Length; i++)
        {
            tg.B.Output($"y{i}", tg.B.MatMul(x, tg.RandW($"w{i}", DataType.Get(fmt), 0.1f, n[i], k)));
        }

        Check(tg, x, k, againstPlain: true, rows: 8, widths: n);
    }

    /// <summary>
    /// <see cref="SharedInputMatMul"/> with a bias row per projection (Qwen2.5's, gpt-oss-20b's q / k / v): single rows run the fused-bias
    /// split-K matvec (as one MULTI_BIAS <c>matvec_sk_multi</c> launch for the group, #60), the buckets the matvec plus the bias Add; each
    /// projection's rows of 2-4-row steps still equal its single-row steps.
    /// </summary>
    [Theory]
    [MemberData(nameof(SharedInputCases))]
    public void SharedInputBiasMatMul(string fmt, int k, string widths)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, k);
        int[] n = [.. widths.Split(',').Select(int.Parse)];
        for (int i = 0; i < n.Length; i++)
        {
            var product = tg.B.MatMul(x, tg.RandW($"w{i}", DataType.Get(fmt), 0.1f, n[i], k));
            tg.B.Output($"y{i}", tg.B.Add(product, tg.WF($"b{i}", Rnd.F(n[i], 3 + i, 0.5f), n[i])));
        }

        Check(tg, x, k, againstPlain: true, widths: n);
    }

    /// <summary>
    /// Expert-indexed matmuls (MoE, 10 of 32 experts per row chosen by a router on the row, so a 4-row step has 40 items, past the
    /// grouped-GEMM switch of the float formats), as the routed experts of a verification step run.
    /// </summary>
    [Theory]
    [InlineData("f32")]
    [InlineData("bf16")]
    [InlineData("f16")]
    [InlineData("q8_0")]
    [InlineData("q4_k")]
    [InlineData("iq1_s")]
    [InlineData("iq4_nl")]
    [InlineData("iq4_xs")]
    public void ExpertMatMul(string fmt)
    {
        const int K = 512;
        const int N = 256;
        const int Experts = 32;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var router = tg.B.MatMul(x, tg.RandW("router", DataType.F32, 0.1f, Experts, K));
        var ids = tg.B.Emit("TopK", [router], Attributes.From(("k", 10L)))[1];
        tg.B.Output("y", tg.B.Emit1("MatMulId", [x, tg.RandW("experts", DataType.Get(fmt), 0.1f, Experts, N, K), ids]));
        Check(tg, x, K, againstPlain: true);
    }

    /// <summary>Shapes for <see cref="IntDotMatMul"/>: the formats whose single rows take the integer-dot matvec, at widths of every int-dot layout.</summary>
    public static IEnumerable<object[]> IntDotCases()
    {
        foreach (var fmt in new[]
                 {
                     "q4_k", "q5_k", "q6_k", "q4_0", "q5_0", "iq4_nl", "iq4_xs", "mxfp4", "q8_0", "nvfp4", "q4z_g32", "q4z_g128", "q8z_g32", "q8z_g128",
                 })
        {
            foreach (var (k, n) in new[] { (256, 64), (2048, 48), (2048, 256), (1024, 1536), (4096, 4096), (5120, 1024), (3072, 8192), (12288, 512) })
            {
                yield return [fmt, k, n];
            }
        }
    }

    /// <summary>
    /// Weights whose single rows take the integer-dot matvec (the K-quants, the 32-value block formats, Q8_0 on SPIR-V, the group-scaled
    /// formats; K split over one to eight subgroups): rows of 2-8-row steps equal single-row steps, and on every vendor both
    /// equal the single-row steps of a plain compile (what decoding without speculation computes), bit for bit. 5-8 rows are where plain
    /// compiles leave the matvec (Q8_0 on both providers #440, K-quants on CUDA #209); row-invariant ones keep them on its single-row layout.
    /// Only the explicit sums of <c>MQ_FMA_CHAIN</c> make the Vulkan variants agree (Q4_0, Q5_0 and the zero-point formats differed from
    /// 2 rows on without it, #440). CUDA keeps the plain sums, which NVRTC contracts alike in every variant; its Q8_0 single rows run the
    /// f32 matvec. Mesa RADV passes too, plain compiles included (#225).
    /// </summary>
    [Theory]
    [MemberData(nameof(IntDotCases))]
    public void IntDotMatMul(string fmt, int k, int n)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, k);
        tg.B.Output("y", tg.B.MatMul(x, tg.RandW("w", DataType.Get(fmt), 0.1f, n, k)));
        Check(tg, x, k, againstPlain: true, rows: 8);
    }

    /// <summary>
    /// Causal attention over a single sequence's cache: steps of 2-8 rows after a 300-row prompt stay on the kernel of single rows
    /// (#450: flash attention took steps of more than 4 rows here, of 8 rows in multi-sequence steps, and rounds differently).
    /// </summary>
    [Theory]
    [InlineData("f16", 64, 4, 2)]
    [InlineData("f16", 128, 16, 8)]
    [InlineData("f16", 256, 8, 2)]
    [InlineData("f32", 64, 4, 2)]
    [InlineData("f16", 64, 16, 1)]
    public void CachedAttention(string cacheType, int d, int hq, int hkv)
    {
        Gpu.Require();
        const int Prompt = 300;
        const int MaxRows = 8;
        var tg = new TG();
        var q = tg.InF("q", TG.T, hq, d);
        var ki = tg.InF("k", TG.T, hkv, d);
        var vi = tg.InF("v", TG.T, hkv, d);
        var kc = tg.State("kc", DataType.Get(cacheType), StateKind.KeyCache, Dim.Sym("ctx"), hkv, d);
        var vc = tg.State("vc", DataType.Get(cacheType), StateKind.ValueCache, Dim.Sym("ctx"), hkv, d);
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        tg.B.Output("o", tg.B.CachedAttention(q, kc, vc, 1f / MathF.Sqrt(d)));
        float[] qs = Rnd.F((Prompt + MaxRows) * hq * d, 1), ks = Rnd.F((Prompt + MaxRows) * hkv * d, 2), vs = Rnd.F((Prompt + MaxRows) * hkv * d, 3);
        Step At(int rows, int past) => new(rows, past,
            (q, qs[(past * hq * d)..((past + rows) * hq * d)]),
            (ki, ks[(past * hkv * d)..((past + rows) * hkv * d)]),
            (vi, vs[(past * hkv * d)..((past + rows) * hkv * d)]));
        List<Step> steps = [At(Prompt, 0), .. Enumerable.Range(0, MaxRows).Select(r => At(1, Prompt + r))];
        steps.AddRange(Enumerable.Range(2, MaxRows - 1).Select(t => At(t, Prompt)));
        var outputs = Diff.RunVulkan(tg.B.Build(), steps, maxTokens: 512, ctx: 512, rowInvariantRows: MaxRows);
        int width = hq * d;
        for (int t = 2; t <= MaxRows; t++)
        {
            for (int r = 0; r < t; r++)
            {
                var row = outputs[MaxRows + t - 1].AsSpan(r * width, width);
                Assert.True(MemoryMarshal.AsBytes(row).SequenceEqual(MemoryMarshal.AsBytes(outputs[1 + r].AsSpan())), $"{t}-row step, row {r}");
            }
        }
    }

    /// <summary>
    /// Sparse attention (an IndexerTopK selection of 32 of the 300+ cached positions, too few for the split forms): steps of 2-8 rows after
    /// a 300-row prompt compute every row as a step of that row alone does, and those single rows equal a plain compile's. #2923: fsel's
    /// rows form (#2886) attended the union of the step's rows' selections, so a verification row's sums followed the other rows'
    /// selections (tiny GigaChat4 verification rows 4.8e-6 off); row-invariant passes now run it with one row per workgroup (FSR_SOLO).
    /// </summary>
    [Theory]
    [InlineData(16, 2)]
    [InlineData(4, 2)]
    public void SparseCachedAttention(int hq, int hkv)
    {
        Gpu.Require();
        const int Prompt = 300, MaxRows = 8, D = 64, IndexHeads = 2, IndexDims = 32, Budget = 32;
        var tg = new TG();
        var q = tg.InF("q", TG.T, hq, D);
        var ki = tg.InF("k", TG.T, hkv, D);
        var vi = tg.InF("v", TG.T, hkv, D);
        var iq = tg.InF("iq", TG.T, IndexHeads, IndexDims);
        var ik = tg.InF("ik", TG.T, 1, IndexDims);
        var iw = tg.InF("iw", TG.T, IndexHeads);
        var kc = tg.State("kc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), hkv, D);
        var vc = tg.State("vc", DataType.F16, StateKind.ValueCache, Dim.Sym("ctx"), hkv, D);
        var keys = tg.State("ikc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), 1, IndexDims);
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        tg.B.CacheWrite(keys, ik);
        tg.B.RuntimeScalar("n_past");
        var selection = tg.B.Emit1("IndexerTopK", [iq, keys, iw], Attributes.From(("k", (long)Budget), ("offset", "n_past")));
        tg.B.Output("o", tg.B.Emit1("CachedAttention", [q, kc, vc, selection],
            Attributes.From(("scale", 1f / MathF.Sqrt(D)), ("offset", "n_past"), ("selection", true))));
        int all = Prompt + MaxRows;
        float[] qs = Rnd.F(all * hq * D, 1).Select(x => x * 4).ToArray(), ks = Rnd.F(all * hkv * D, 2), vs = Rnd.F(all * hkv * D, 3);
        float[] iqs = Rnd.F(all * IndexHeads * IndexDims, 4), iks = Rnd.F(all * IndexDims, 5), iws = Rnd.F(all * IndexHeads, 6);
        Step At(int rows, int past) => new(rows, past,
            (q, qs[(past * hq * D)..((past + rows) * hq * D)]),
            (ki, ks[(past * hkv * D)..((past + rows) * hkv * D)]),
            (vi, vs[(past * hkv * D)..((past + rows) * hkv * D)]),
            (iq, iqs[(past * IndexHeads * IndexDims)..((past + rows) * IndexHeads * IndexDims)]),
            (ik, iks[(past * IndexDims)..((past + rows) * IndexDims)]),
            (iw, iws[(past * IndexHeads)..((past + rows) * IndexHeads)]));
        List<Step> steps = [At(Prompt, 0), .. Enumerable.Range(0, MaxRows).Select(r => At(1, Prompt + r))];
        steps.AddRange(Enumerable.Range(2, MaxRows - 1).Select(t => At(t, Prompt)));
        var graph = tg.B.Build();
        var outputs = Diff.RunVulkan(graph, steps, maxTokens: 512, ctx: 512, rowInvariantRows: MaxRows);
        var plain = Diff.RunVulkan(graph, steps[..(MaxRows + 1)], maxTokens: 512, ctx: 512);
        int width = hq * D;
        for (int r = 0; r < MaxRows; r++)
        {
            Assert.True(MemoryMarshal.AsBytes(outputs[1 + r].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(plain[1 + r].AsSpan())),
                $"single row {r}: row-invariant compile vs plain compile");
        }

        for (int t = 2; t <= MaxRows; t++)
        {
            for (int r = 0; r < t; r++)
            {
                var row = outputs[MaxRows + t - 1].AsSpan(r * width, width);
                Assert.True(MemoryMarshal.AsBytes(row).SequenceEqual(MemoryMarshal.AsBytes(outputs[1 + r].AsSpan())), $"{t}-row step, row {r}");
            }
        }
    }

    /// <summary>
    /// Runs rows 1-<paramref name="rows"/> one per step, then the same rows in one step of 2 to <paramref name="rows"/> rows each, and compares
    /// bit for bit; <paramref name="againstPlain"/> also compares the single-row steps with those of a compile without row invariance
    /// (every vendor and provider: plain and row-invariant compiles share the explicit sums, <c>MV_FMA_CHAIN</c> of the f32 matvecs on every
    /// target, #284 / #451, and <c>MQ_FMA_CHAIN</c> of the integer-dot matvec on SPIR-V, #102 / #79).
    /// </summary>
    private static void Check(TG tg, Value x, int k, bool againstPlain = false, int rows = 4, int[]? widths = null)
    {
        Gpu.Require();
        var data = Rnd.F((long)rows * k, 7);
        var graph = tg.B.Build();
        var steps = new List<Step>();
        for (int r = 0; r < rows; r++)
        {
            steps.Add(new Step(1, 0, (x, data[(r * k)..((r + 1) * k)])));
        }

        for (int t = 2; t <= rows; t++)
        {
            steps.Add(new Step(t, 0, (x, data[..(t * k)])));
        }

        var outputs = Diff.RunVulkan(graph, steps, maxTokens: 16, rowInvariantRows: rows);
        var single = outputs[..rows];
        // The transposed subgroup sums of the split-K matvecs equal the driver's own sums (#510), and the integer-dot matvec's aligned loads
        // change no value (#517).
        foreach (string feature in new[] { Runtime.DeviceFeatures.SubgroupSumTree, Runtime.DeviceFeatures.AlignedVectorLoads, Runtime.DeviceFeatures.AlignedSkinnyLoads })
        {
            if (!againstPlain || !Gpu.Device!.Info.Features.Contains(feature))
            {
                continue;
            }

            var without = Diff.RunVulkan(graph, steps, maxTokens: 16, disabledFeatures: new HashSet<string> { feature }, rowInvariantRows: rows);
            for (int s = 0; s < steps.Count; s++)
            {
                int at = MemoryMarshal.Cast<float, int>(outputs[s]).CommonPrefixLength(MemoryMarshal.Cast<float, int>(without[s]));
                Assert.True(at == outputs[s].Length, $"step {s}, value {at} differs without {feature}");
            }
        }

        if (againstPlain)
        {
            var plain = Diff.RunVulkan(graph, steps, maxTokens: 16);
            for (int r = 0; r < rows; r++)
            {
                for (int i = 0; i < plain[r].Length; i++)
                {
                    if (BitConverter.SingleToInt32Bits(plain[r][i]) != BitConverter.SingleToInt32Bits(single[r][i]))
                    {
                        Assert.Fail($"row {r}, column {i}: {single[r][i]:R} in a row-invariant single-row step vs {plain[r][i]:R} in a plain one");
                    }
                }
            }

            // Steps that bind the step kind to 0 (a speculative decoder's prompt chunks, #794) run the plain compile's kernels at every row count.
            var plainSteps = Diff.RunVulkan(graph, [.. steps.Take(plain.Count).Select(s => s with { Symbols = new Dictionary<string, long> { [Models.WellKnown.RowInvariantStepSymbol] = 0 } })],
                maxTokens: 16, rowInvariantRows: rows);
            for (int s = 0; s < plain.Count; s++)
            {
                int at = MemoryMarshal.Cast<float, int>(plain[s]).CommonPrefixLength(MemoryMarshal.Cast<float, int>(plainSteps[s]));
                Assert.True(at == plain[s].Length, $"step {s} ({steps[s].T} rows), value {at}: a plain step of the row-invariant compile differs from the plain compile");
            }
        }

        for (int t = 2; t <= rows; t++)
        {
            var batched = outputs[rows + t - 2];
            int[] outputWidths = widths ?? [batched.Length / t];
            int batchedBase = 0, singleBase = 0;
            for (int o = 0; o < outputWidths.Length; o++)
            {
                int width = outputWidths[o];
                for (int r = 0; r < t; r++)
                {
                    for (int i = 0; i < width; i++)
                    {
                        float b = batched[batchedBase + r * width + i], s = single[r][singleBase + i];
                        if (BitConverter.SingleToInt32Bits(b) != BitConverter.SingleToInt32Bits(s))
                        {
                            Assert.Fail($"{t}-row step, output {o}, row {r}, column {i}: {b:R} vs {s:R} in a single-row step");
                        }
                    }
                }

                batchedBase += t * width;
                singleBase += width;
            }
        }
    }
}
