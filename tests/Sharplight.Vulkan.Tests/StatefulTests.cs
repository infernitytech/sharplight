using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

public sealed class StatefulTests
{
    [Theory]
    [InlineData("f16", 16, 16, 6, 2)]
    [InlineData("f32", 16, 16, 6, 2)]
    [InlineData("f16", 24, 32, 4, 4)]
    [InlineData("f32", 64, 64, 8, 1)]
    [InlineData("f16", 128, 128, 4, 2)]
    [InlineData("q8_0", 64, 64, 8, 1)]
    [InlineData("q8_0", 128, 128, 4, 2)]
    [InlineData("q4_0", 128, 128, 4, 2)]
    [InlineData("q4_0", 64, 96, 6, 3)]
    [InlineData("f8e4m3_b32", 64, 64, 8, 1)]
    [InlineData("f8e4m3_b32", 128, 128, 4, 2)]
    [InlineData("f8e4m3_b32", 64, 96, 6, 3)]
    [InlineData("f16", 12, 12, 4, 2)]   // head sizes that are not a multiple of 8: the per-head kernel with one key element per load
    [InlineData("f32", 20, 12, 6, 3)]
    public void CachedAttentionAcrossSteps(string cacheType, int D, int Dv, int Hq, int Hkv)
        => CachedAttention(cacheType, D, Dv, Hq, Hkv, [5, 3, 1, 1, 7, 1], 40);

    // Long prefill chunks: several key blocks, partial query blocks, GQA (the tensor-core flash-attention path when available).
    [Theory]
    [InlineData("f16", 128, 128, 8, 2)]
    [InlineData("f16", 256, 256, 4, 1)]
    [InlineData("f16", 256, 256, 8, 2)]
    [InlineData("f16", 512, 512, 8, 2)]   // head dimensions split between subgroup / warp pairs (Gemma 4's global layers)
    [InlineData("f16", 64, 128, 6, 3)]
    [InlineData("f32", 128, 128, 4, 2)]
    [InlineData("q8_0", 128, 128, 8, 2)]
    [InlineData("q8_0", 256, 256, 4, 1)]
    [InlineData("q8_0", 512, 512, 8, 2)]   // fe over q8_0 rows with split head dimensions
    [InlineData("q4_0", 256, 256, 4, 1)]
    [InlineData("f8e4m3_b32", 128, 128, 8, 2)]
    [InlineData("f8e4m3_b32", 64, 64, 8, 2)]
    [InlineData("f8e4m3_b32", 256, 256, 4, 1)]
    [InlineData("f8e4m3_b32", 512, 512, 8, 2)]   // fe over f8e4m3_b32 rows with split head dimensions (#1325)
    [InlineData("f16", 12, 12, 4, 2)]
    public void CachedAttentionLongPrefill(string cacheType, int D, int Dv, int Hq, int Hkv)
        => CachedAttention(cacheType, D, Dv, Hq, Hkv, [70, 33, 1, 5], 120);

    /// <summary>
    /// Prompt steps against a long cache (#1332): from n_past 4,096 on, <c>fe</c>'s causal blocks split their keys into ranges of about
    /// 4,096 (FE_KCHUNK; 3 at most for this context) merged by the combine, which skips the rows of one-range blocks (the first two
    /// steps, the partial block of the 700-row step's neighbours); head sizes 128 (128-row blocks) and 256 (64-row blocks, Qwen3.8's).
    /// </summary>
    [Theory]
    [InlineData("f16", 256, 8, 2)]
    [InlineData("f16", 128, 8, 2)]
    [InlineData("q8_0", 256, 4, 1)]
    public void CachedAttentionLongContextKeyRanges(string cacheType, int D, int Hq, int Hkv)
        => CachedAttention(cacheType, D, D, Hq, Hkv, [2048, 2048, 2048, 2048, 700, 1, 300], 12288);

    /// <summary>
    /// Scores that drift along the cache (#2277): Metal's <c>fm</c> keeps a reference per row for its online softmax and moves it only when a
    /// tile's score passes it by more than its headroom, so KV head 0's keys rise slowly (the maximum creeps up inside the headroom, then
    /// the reference jumps), head 1's fall (the reference stays at the first keys and later probabilities sink far below it), and every
    /// 97th key spikes by <paramref name="spike"/>; two prompt steps (tiles of cached keys, then the causal ones) and a decode row.
    /// </summary>
    [Theory]
    [InlineData(128, 0.02f, 9f)]
    [InlineData(128, 0.05f, 0f)]
    [InlineData(64, 0.008f, 5f)]
    [InlineData(256, 0.05f, 9f)]
    public void CachedAttentionDriftingScores(int D, float rate, float spike)
    {
        Gpu.Require();
        int Hq = 8, Hkv = 2, ctx = 1280;
        int[] chunks = [600, 600, 1];
        float scale = 1f / MathF.Sqrt(D);
        int total = chunks.Sum();
        var tg = new TG();
        var T = TG.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var vi = tg.InF("v", T, Hkv, D);
        var kc = tg.State("kc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", DataType.F16, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        tg.B.CacheWrite(kc, ki); tg.B.CacheWrite(vc, vi);
        tg.B.Output("o", tg.B.CachedAttention(qi, kc, vc, scale));
        // q = noise + 1 and k = 0.3 noise + drift / sqrt(D) per element: a score is about the key's drift.
        var q = Rnd.F(total * Hq * D, 1).Select(x => x + 1f).ToArray();
        var k = Rnd.F(total * Hkv * D, 2);
        var v = Rnd.F(total * Hkv * D, 3);
        for (int j = 0; j < total; j++)
        {
            for (int h = 0; h < Hkv; h++)
            {
                float drift = (h == 0 ? rate : -rate) * j + (j % 97 == 96 ? spike : 0f);
                for (int d = 0; d < D; d++)
                {
                    int i = (j * Hkv + h) * D + d;
                    k[i] = 0.3f * k[i] + drift * scale;
                }
            }
        }

        var steps = new List<Step>();
        int past = 0;
        foreach (int c in chunks)
        {
            steps.Add(new Step(c, past, (qi, q[(past * Hq * D)..((past + c) * Hq * D)]), (ki, k[(past * Hkv * D)..((past + c) * Hkv * D)]), (vi, v[(past * Hkv * D)..((past + c) * Hkv * D)])));
            past += c;
        }

        Diff.Check("CachedAttention.drift", tg.B.Build(), steps, atol: 1e-3, rtol: 1e-2, maxTokens: chunks.Max(), ctx: ctx, what: $"D={D} rate={rate} spike={spike}");
    }

    /// <summary>
    /// Decode steps of a few rows over ~3000 keys with many KV heads: each row's keys split into a few ranges (decode_split_keys:
    /// from the key count, at most the workgroup target's count), merged by the combine.
    /// </summary>
    [Fact]
    public void CachedAttentionFewLongRows()
        => CachedAttention("f16", 16, 16, 128, 128, [2048, 1024, 4, 3, 2], 4096);

    /// <summary>
    /// Split-K decode steps whose key ranges the last workgroup of a row merges (#934: on Metal through coherent device memory,
    /// <see cref="DeviceFeatures.CoherentDeviceMemory"/>) give the same bits as the separate combine launch, in every repeated run:
    /// Qwen3-0.6B's attention shape (16 query heads on 8 KV heads of 128) over ~3000 keys, 1 to 16 rows per step.
    /// </summary>
    [Fact]
    public void CachedAttentionFusedCombineMatchesTheCombineLaunch()
    {
        const int D = 128, Hq = 16, Hkv = 8;
        int[] chunks = [2048, 1024, 16, 9, 1, 16, 8];
        var tg = new TG();
        var qi = tg.InF("q", TG.T, Hq, D);
        var ki = tg.InF("k", TG.T, Hkv, D);
        var vi = tg.InF("v", TG.T, Hkv, D);
        var kc = tg.State("kc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", DataType.F16, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        tg.B.Output("o", tg.B.CachedAttention(qi, kc, vc, 1f / MathF.Sqrt(D)));
        var graph = tg.B.Build();
        int total = chunks.Sum();
        var q = Rnd.F(total * Hq * D, 11);
        var k = Rnd.F(total * Hkv * D, 12);
        var v = Rnd.F(total * Hkv * D, 13);
        var steps = new List<Step>();
        int past = 0;
        foreach (int c in chunks)
        {
            steps.Add(new Step(c, past, (qi, q[(past * Hq * D)..((past + c) * Hq * D)]), (ki, k[(past * Hkv * D)..((past + c) * Hkv * D)]), (vi, v[(past * Hkv * D)..((past + c) * Hkv * D)])));
            past += c;
        }

        var separate = Diff.RunVulkan(graph, steps, chunks.Max(), 4096, new HashSet<string> { DeviceFeatures.CoherentDeviceMemory });
        for (int run = 0; run < 4; run++)
        {
            var fused = Diff.RunVulkan(graph, steps, chunks.Max(), 4096);
            for (int i = 2; i < steps.Count; i++)
            {
                Assert.True(separate[i].AsSpan().SequenceEqual(fused[i]), $"run {run}, step {i} ({chunks[i]} rows): fused combine differs from the combine launch");
            }
        }
    }

    /// <summary>
    /// Decode steps of grouped-query heads whose merged width (heads per block times the head size) takes the separate combine: on CUDA
    /// the tensor-core decode kernel (attn_decode_native.cu), with a row's ~3000 keys in several ranges and in one.
    /// </summary>
    [Theory]
    [InlineData(64, 16, 2)]
    [InlineData(64, 64, 8)]
    [InlineData(128, 16, 4)]
    [InlineData(64, 16, 2, "f8e4m3_b32")]
    [InlineData(128, 16, 4, "f8e4m3_b32")]
    [InlineData(128, 32, 8, "f8e4m3_b32")]
    public void CachedAttentionGroupedDecode(int D, int Hq, int Hkv, string cacheType = "f16")
        => CachedAttention(cacheType, D, D, Hq, Hkv, [2048, 1024, 4, 3, 2, 1], 4096);

    /// <summary>
    /// Decode rows of head sizes 256 and 512 with grouped heads (Qwen3.5 / 3.8, Gemma 4's window and global layers): on CUDA the wide
    /// form of the tensor-core decode kernel (attn_decode_native.cu, tiles shared by the block's warps), with sliding windows, soft
    /// caps and sinks, rows whose keys split into several ranges, rows of a single range and batches of a few rows.
    /// </summary>
    [Theory]
    [InlineData(256, 24, 4, 0, 0f, false)]
    [InlineData(256, 32, 16, 100, 0f, false)]
    [InlineData(256, 8, 1, 0, 50f, false)]
    [InlineData(512, 32, 4, 0, 0f, true)]
    [InlineData(512, 16, 2, 40, 30f, true)]
    [InlineData(512, 8, 4, 0, 0f, false)]
    [InlineData(256, 24, 4, 0, 0f, false, "q8_0")]
    [InlineData(512, 32, 4, 0, 0f, true, "q8_0")]
    [InlineData(512, 16, 2, 40, 30f, true, "q8_0")]
    [InlineData(256, 24, 4, 0, 0f, false, "f8e4m3_b32")]
    [InlineData(128, 16, 4, 0, 0f, true)]   // #2425: Metal's register form of fm (head sizes up to 128) with per-head sinks
    [InlineData(64, 8, 2, 0, 0f, true, "q8_0")]
    public void CachedAttentionWideDecode(int D, int Hq, int Hkv, int window, float softcap, bool sinks, string cacheType = "f16")
    {
        Gpu.Require();
        int ctx = 1280;
        float scale = 1f / MathF.Sqrt(D);
        int[] chunks = [700, 1, 1, 5, 1, 300, 1, 2, 1, 3];
        int total = chunks.Sum();
        var tg = new TG();
        var T = TG.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var vi = tg.InF("v", T, Hkv, D);
        var kc = tg.State("kc", DataType.Get(cacheType), StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", DataType.Get(cacheType), StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        tg.B.CacheWrite(kc, ki); tg.B.CacheWrite(vc, vi);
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
        Value[] inputs = [qi, kc, vc];
        if (sinks)
        {
            attrs.Add(("sinks", true));
            inputs = [qi, kc, vc, tg.RandW("sinks", DataType.F32, 4f, Hq)];
        }

        tg.B.Output("o", tg.B.Emit1("CachedAttention", inputs, Attributes.From([.. attrs])));
        var q = Rnd.F(total * Hq * D, 1).Select(x => x * 3).ToArray();
        var k = Rnd.F(total * Hkv * D, 2);
        var v = Rnd.F(total * Hkv * D, 3);
        var steps = new List<Step>();
        int past = 0;
        foreach (int c in chunks)
        {
            steps.Add(new Step(c, past, (qi, q[(past * Hq * D)..((past + c) * Hq * D)]), (ki, k[(past * Hkv * D)..((past + c) * Hkv * D)]), (vi, v[(past * Hkv * D)..((past + c) * Hkv * D)])));
            past += c;
        }
        // f16 caches run on tensor cores with f16 queries and probabilities: allow for their rounding. q8_0 caches are quantized by both
        // backends, which may round a value to a neighbouring quant.
        // f8e4m3_b32: queries scaled by 3 sharpen the softmax, so one E4M3 code (1/16 apart) rounded the other way moves an output by ~1e-2.
        var (atol, rtol) = cacheType switch { "f16" => (1e-3, 3e-3), "f8e4m3_b32" => (1e-2, 3e-2), _ => (3e-3, 1e-2) };
        Diff.Check("CachedAttention.wide", tg.B.Build(), steps, atol: atol, rtol: rtol, maxTokens: chunks.Max(), ctx: ctx,
            what: $"{cacheType} D={D} Hq={Hq} Hkv={Hkv} window={window} softcap={softcap} sinks={sinks}");
    }

    private static void CachedAttention(string cacheType, int D, int Dv, int Hq, int Hkv, int[] chunks, int ctx)
    {
        Gpu.Require();
        float scale = 1f / MathF.Sqrt(D);
        int total = chunks.Sum();
        var tg = new TG();
        var T = TG.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var vi = tg.InF("v", T, Hkv, Dv);
        var ct = DataType.Get(cacheType);
        var kc = tg.State("kc", ct, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", ct, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, Dv);
        tg.B.CacheWrite(kc, ki); tg.B.CacheWrite(vc, vi);
        tg.B.Output("o", tg.B.CachedAttention(qi, kc, vc, scale));
        var q = Rnd.F(total * Hq * D, 1);
        var k = Rnd.F(total * Hkv * D, 2);
        var v = Rnd.F(total * Hkv * Dv, 3);
        var steps = new List<Step>();
        int past = 0;
        foreach (int c in chunks)
        {
            steps.Add(new Step(c, past, (qi, q[(past * Hq * D)..((past + c) * Hq * D)]), (ki, k[(past * Hkv * D)..((past + c) * Hkv * D)]), (vi, v[(past * Hkv * Dv)..((past + c) * Hkv * Dv)])));
            past += c;
        }
        // f16 caches may run on tensor cores with f16 queries and probabilities: allow for their rounding. Quantized caches are
        // quantized by both backends, which may round a value to neighbouring quants (one quant step of a block).
        // E4M3 codes are 1/16 apart relative to the value: a code rounded the other way moves an output more than a q8_0 quant.
        var (atol, rtol) = cacheType switch { "f16" => (3e-4, 3e-3), "f32" => (3e-5, 2e-4), "q8_0" => (2e-3, 1e-2), "f8e4m3_b32" => (5e-3, 2e-2), _ => (2e-2, 5e-2) };
        Diff.Check("CachedAttention", tg.B.Build(), steps, atol: atol, rtol: rtol, maxTokens: chunks.Max(), ctx: ctx, what: $"{cacheType} D={D} Hq={Hq} Hkv={Hkv}");
    }

    /// <summary>Sliding window, soft cap and ALiBi biases on the scalar, split-K decode and flash kernels.</summary>
    [Theory]
    [InlineData(4, 0f, false)]
    [InlineData(0, 20f, false)]
    [InlineData(5, 30f, false)]
    [InlineData(150, 0f, false)]
    [InlineData(0, 0f, true)]
    [InlineData(5, 0f, true)]
    public void CachedAttentionWindowAndSoftcap(int window, float softcap, bool alibi)
    {
        Gpu.Require();
        int Hq = 4;
        int Hkv = 2;
        int D = 32;
        int ctx = 256;
        float scale = 1f / MathF.Sqrt(D);
        int[] chunks = [6, 3, 1, 1, 180, 1];
        int total = chunks.Sum();
        var tg = new TG();
        var T = TG.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var vi = tg.InF("v", T, Hkv, D);
        var kc = tg.State("kc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", DataType.F16, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        tg.B.CacheWrite(kc, ki); tg.B.CacheWrite(vc, vi);
        var attrs = new List<(string, object)> { ("scale", scale), ("offset", "n_past") };
        if (window > 0)
        {
            attrs.Add(("window", window));
        }

        if (softcap > 0)
        {
            attrs.Add(("softcap", softcap));
        }

        if (alibi)
        {
            attrs.Add(("alibi_slopes", new[] { 0.25f, 0.0625f, 0.015625f, 0.5f }));
        }

        tg.B.RuntimeScalar("n_past");
        tg.B.Output("o", tg.B.Emit1("CachedAttention", [qi, kc, vc], Attributes.From([.. attrs])));
        var q = Rnd.F(total * Hq * D, 1).Select(x => x * 4).ToArray();
        var k = Rnd.F(total * Hkv * D, 2);
        var v = Rnd.F(total * Hkv * D, 3);
        var steps = new List<Step>();
        int past = 0;
        foreach (int c in chunks)
        {
            steps.Add(new Step(c, past, (qi, q[(past * Hq * D)..((past + c) * Hq * D)]), (ki, k[(past * Hkv * D)..((past + c) * Hkv * D)]), (vi, v[(past * Hkv * D)..((past + c) * Hkv * D)])));
            past += c;
        }
        // f16 caches may run on the tensor-core flash kernel (f16 Q and P).
        Diff.Check("CachedAttention.window", tg.B.Build(), steps, atol: 1e-3, rtol: 3e-3, maxTokens: 192, ctx: ctx, what: $"window={window} softcap={softcap} alibi={alibi}");
    }

    /// <summary>
    /// One cache for keys and values (multi-head latent attention): <c>v_dims</c> values are the prefix of each D-wide row. The
    /// single-row steps take the split-K decode kernel, the long chunk the flash kernel.
    /// </summary>
    [Theory]
    [InlineData("f16", 96, 64, 4, 4)]
    [InlineData("f32", 96, 64, 8, 2)]
    public void CachedAttentionValuePrefix(string cacheType, int D, int valueDims, int Hq, int Hkv)
        => ValuePrefixAttention(cacheType, D, valueDims, Hq, Hkv, [6, 3, 1, 1, 180, 1], 256, 1f);

    /// <summary>
    /// Absorbed multi-head latent attention shapes (DeepSeek-V2: 576-wide rows, 512 values, 16 heads; MiniCPM3: 288 / 256,
    /// 40 heads, so a query's heads span three 16-row tiles): the tensor-core <c>fa_mqa</c> kernel for prefill chunks and, for
    /// the single rows at a few hundred keys, its split-key form with the combine. f32 caches keep the exact kernels.
    /// </summary>
    [Theory]
    [InlineData("f16", 576, 512, 16, 1)]
    [InlineData("f16", 288, 256, 40, 1)]
    [InlineData("f16", 576, 512, 32, 2)]
    [InlineData("f32", 576, 512, 16, 1)]
    [InlineData("q8_0", 576, 512, 16, 1)]
    [InlineData("q4_0", 288, 256, 40, 1)]
    [InlineData("f8e4m3_b32", 576, 512, 16, 1)]
    public void CachedAttentionLatentShapes(string cacheType, int D, int valueDims, int Hq, int Hkv)
        => ValuePrefixAttention(cacheType, D, valueDims, Hq, Hkv, [70, 3, 1, 250, 1, 1, 40], 384, 8f);

    // queryScale > 1 spreads the scores, so running maxima grow during the key loop (the lazy rescale of fa_mqa).
    private static void ValuePrefixAttention(string cacheType, int D, int valueDims, int Hq, int Hkv, int[] chunks, int ctx, float queryScale)
    {
        Gpu.Require();
        int total = chunks.Sum();
        var tg = new TG();
        var T = TG.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var kc = tg.State("kc", DataType.Get(cacheType), StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        tg.B.CacheWrite(kc, ki);
        tg.B.RuntimeScalar("n_past");
        var attrs = Attributes.From(("scale", 1f / MathF.Sqrt(D)), ("offset", "n_past"), ("v_dims", (long)valueDims));
        tg.B.Output("o", tg.B.Emit1("CachedAttention", [qi, kc, kc], attrs));
        var q = Rnd.F(total * Hq * D, 1, queryScale);
        var k = Rnd.F(total * Hkv * D, 2);
        var steps = new List<Step>();
        int past = 0;
        foreach (int c in chunks)
        {
            steps.Add(new Step(c, past, (qi, q[(past * Hq * D)..((past + c) * Hq * D)]), (ki, k[(past * Hkv * D)..((past + c) * Hkv * D)])));
            past += c;
        }
        var (atol, rtol) = cacheType switch { "q8_0" => (5e-3, 1e-2), "f8e4m3_b32" => (1e-2, 2e-2), "q4_0" => (3e-2, 5e-2), _ => (1e-3, 3e-3) };
        Diff.Check("CachedAttention.vprefix", tg.B.Build(), steps, atol: atol, rtol: rtol, maxTokens: chunks.Max(), ctx: ctx, what: $"{cacheType} D={D} v_dims={valueDims}");
    }

    // Attention sinks: decode (split-K + combine), short chunks, and long prefill chunks (flash kernel), full and windowed.
    [Theory]
    [InlineData("f16", 0, 8)]
    [InlineData("f16", 17, 8)]
    [InlineData("f32", 0, 8)]
    [InlineData("f32", 40, 8)]
    [InlineData("f16", 0, 16)]   // 8 heads per KV head: the tensor-core decode kernel on CUDA
    [InlineData("f16", 40, 16)]
    public void CachedAttentionSinks(string cacheType, int window, int Hq)
    {
        Gpu.Require();
        int Hkv = 2;
        int D = 64;
        int ctx = 256;
        float scale = 1f / MathF.Sqrt(D);
        int[] chunks = [6, 3, 1, 1, 150, 1, 1];
        int total = chunks.Sum();
        var tg = new TG();
        var T = TG.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var vi = tg.InF("v", T, Hkv, D);
        var ct = DataType.Get(cacheType);
        var kc = tg.State("kc", ct, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", ct, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        var sinks = tg.RandW("sinks", DataType.F32, 4f, Hq);
        tg.B.CacheWrite(kc, ki); tg.B.CacheWrite(vc, vi);
        var attrs = new List<(string, object)> { ("scale", scale), ("offset", "n_past") };
        if (window > 0)
        {
            attrs.Add(("window", window));
        }

        tg.B.RuntimeScalar("n_past");
        attrs.Add(("sinks", true));
        tg.B.Output("o", tg.B.Emit1("CachedAttention", [qi, kc, vc, sinks], Attributes.From([.. attrs])));
        var q = Rnd.F(total * Hq * D, 1).Select(x => x * 3).ToArray();
        var k = Rnd.F(total * Hkv * D, 2);
        var v = Rnd.F(total * Hkv * D, 3);
        var steps = new List<Step>();
        int past = 0;
        foreach (int c in chunks)
        {
            steps.Add(new Step(c, past, (qi, q[(past * Hq * D)..((past + c) * Hq * D)]), (ki, k[(past * Hkv * D)..((past + c) * Hkv * D)]), (vi, v[(past * Hkv * D)..((past + c) * Hkv * D)])));
            past += c;
        }
        Diff.Check("CachedAttention.sinks", tg.B.Build(), steps, atol: 1e-3, rtol: 3e-3, maxTokens: 160, ctx: ctx, what: $"{cacheType} window={window} Hq={Hq}");
    }

    // Sinks on long prefill chunks (gpt-oss's shape: head size 64, 8 query heads per KV head, full and 128-key windows): several
    // causal flash blocks and key tiles per head, a chunk after a cached prefix, then decode rows. Sinks span [-4, 4) (gpt-oss's
    // are about [-2.5, 8]); queryScale 8 and 16 give peaked rows (scores up to about +-30, most probabilities below f16's normal
    // range). The chunk-pinned cases add a chunk longer than the context, a no-op that keeps the prompt rows on `fa` (the causal
    // `fe` takes no chunks), so `fa` stays covered in gpt-oss's window + sink form now that `fe` runs it by default (#62).
    [Theory]
    [InlineData(0, 3f, false)]
    [InlineData(128, 3f, false)]
    [InlineData(128, 8f, false)]
    [InlineData(128, 16f, false)]
    [InlineData(0, 3f, true)]
    [InlineData(128, 3f, true)]
    [InlineData(128, 8f, true)]
    [InlineData(128, 16f, true)]
    public void CachedAttentionSinksLongPrefill(int window, float queryScale, bool pinFa)
    {
        Gpu.Require();
        int Hq = 16;
        int Hkv = 2;
        int D = 64;
        int ctx = 1024;
        float scale = 1f / MathF.Sqrt(D);
        int[] chunks = [520, 300, 1, 1];
        int total = chunks.Sum();
        var tg = new TG();
        var T = TG.T;
        var qi = tg.InF("q", T, Hq, D);
        var ki = tg.InF("k", T, Hkv, D);
        var vi = tg.InF("v", T, Hkv, D);
        var kc = tg.State("kc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", DataType.F16, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        // Sinks around the scores' range, so some rows' denominators are dominated by them and some not.
        var sinks = tg.RandW("sinks", DataType.F32, 4f, Hq);
        tg.B.CacheWrite(kc, ki); tg.B.CacheWrite(vc, vi);
        var attrs = new List<(string, object)> { ("scale", scale), ("offset", "n_past"), ("sinks", true) };
        if (window > 0)
        {
            attrs.Add(("window", window));
        }

        if (pinFa)
        {
            attrs.Add(("chunk", 4 * ctx));
        }

        tg.B.RuntimeScalar("n_past");
        tg.B.Output("o", tg.B.Emit1("CachedAttention", [qi, kc, vc, sinks], Attributes.From([.. attrs])));
        var q = Rnd.F(total * Hq * D, 11).Select(x => x * queryScale).ToArray();
        var k = Rnd.F(total * Hkv * D, 12);
        var v = Rnd.F(total * Hkv * D, 13);
        var steps = new List<Step>();
        int past = 0;
        foreach (int c in chunks)
        {
            steps.Add(new Step(c, past, (qi, q[(past * Hq * D)..((past + c) * Hq * D)]), (ki, k[(past * Hkv * D)..((past + c) * Hkv * D)]), (vi, v[(past * Hkv * D)..((past + c) * Hkv * D)])));
            past += c;
        }

        // The f16 query rounding errs in proportion to the scores' magnitude.
        double widen = Math.Max(1, queryScale / 6);
        Diff.Check("CachedAttention.sinks.long", tg.B.Build(), steps, atol: 1e-3 * widen, rtol: 3e-3 * widen, maxTokens: 520, ctx: ctx,
            what: $"window={window} q*{queryScale} pinFa={pinFa}");
    }

    [Fact]
    public void CachedAttentionWithStridedQueryAndKv()
    {
        Gpu.Require();
        int Hq = 4;
        int Hkv = 2;
        int D = 16;
        int ctx = 32;
        var tg = new TG();
        var T = TG.T;
        var qf = tg.InF("qf", T, Hq, 2 * D);                      // q and gate interleaved per head (Qwen3.5 style)
        var q = tg.B.Slice(qf, 2, 0, D);
        var kf = tg.InF("kf", T, Hkv, 2 * D);
        var k = tg.B.Slice(kf, 2, D, D);
        var vf = tg.InF("vf", T, Hkv, D);
        var kc = tg.State("kc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", DataType.F16, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        tg.B.CacheWrite(kc, k); tg.B.CacheWrite(vc, vf);
        tg.B.Output("o", tg.B.CachedAttention(q, kc, vc, 0.25f));
        int[] chunks = [4, 1, 2]; int[] pasts = [0, 4, 5];
        var steps = chunks.Select((c, i) => new Step(c, pasts[i], (qf, Rnd.F(c * Hq * 2 * D, 10 + i)), (kf, Rnd.F(c * Hkv * 2 * D, 20 + i)), (vf, Rnd.F(c * Hkv * D, 30 + i)))).ToList();
        Diff.Check("CachedAttention.strided", tg.B.Build(), steps, atol: 3e-5, rtol: 2e-4, maxTokens: 8, ctx: ctx);
    }

    [Theory]
    [InlineData(20, 4, true)]
    [InlineData(20, 4, false)]
    [InlineData(600, 4, true)]
    [InlineData(33, 2, true)]
    [InlineData(16, 6, false)]
    public void CausalConvAcrossSteps(int C, int K, bool silu)
    {
        Gpu.Require();
        var tg = new TG();
        var x = tg.InF("x", TG.T, C);
        var w = tg.RandW("w", DataType.F32, 1f, C, K);
        var state = tg.State("cs", DataType.F32, StateKind.Recurrent, K - 1, C);
        tg.B.Output("y", tg.B.Emit("CausalConv1d", [x, w, state], Attributes.From(("activation", silu ? "silu" : "none")), writes: [state])[0]);
        int[] chunks = [3, 1, 1, 5, 2];
        var steps = chunks.Select((c, i) => new Step(c, 0, (x, Rnd.F((long)c * C, 100 + i)))).ToList();
        Diff.Check("CausalConv1d", tg.B.Build(), steps, atol: 2e-5, rtol: 1e-4, maxTokens: 8, what: $"C={C} K={K} silu={silu}");
    }

    /// <summary>
    /// The token-by-token gated delta rule against the CPU oracle over several steps; with a 16-bit state (rounded after every
    /// token row on both sides) the tolerance covers roundings that land on the other side of a tie-break.
    /// </summary>
    [Theory]
    [InlineData(2, 4, 16, 8, "f32")]
    [InlineData(1, 3, 128, 128, "f32")]
    [InlineData(4, 4, 32, 64, "f32")]
    [InlineData(2, 2, 64, 32, "f32")]
    [InlineData(2, 4, 16, 8, "bf16")]
    [InlineData(1, 3, 128, 128, "bf16")]
    [InlineData(2, 2, 64, 32, "f16")]
    [InlineData(1, 3, 128, 128, "f16")]
    public void GatedDeltaRuleAcrossSteps(int Hk, int Hv, int Dk, int Dv, string stateType)
    {
        Gpu.Require();
        var (g, splits) = DeltaRuleSteps(Hk, Hv, Dk, Dv, DataType.Get(stateType), [3, 1, 2, 1]);
        var steps = splits[0];
        var (atol, rtol) = stateType == "f32" ? (2e-4, 2e-3) : (2e-3, 2e-2);
        Diff.Check("GatedDeltaRule", g, steps, atol: atol, rtol: rtol, maxTokens: 8, what: $"Hk={Hk} Hv={Hv} Dk={Dk} Dv={Dv} state={stateType}");
    }

    /// <summary>
    /// A 16-bit state is rounded after every token row, so the token-by-token kernel gives bit-identical outputs however the
    /// tokens are split into steps (a several-row speculative verification run matches decoding one token at a time).
    /// </summary>
    [Theory]
    [InlineData("bf16")]
    [InlineData("f16")]
    [InlineData("f32")]
    public void GatedDeltaRuleOutputsDoNotDependOnStepSplit(string stateType)
    {
        Gpu.Require();
        var type = DataType.Get(stateType);
        var (g, splits) = DeltaRuleSteps(1, 3, 128, 128, type, [4, 1, 3], [1, 1, 1, 1, 1, 1, 1, 1]);
        float[] a = [.. Diff.RunVulkan(g, splits[0], maxTokens: 8).SelectMany(x => x)];
        float[] b = [.. Diff.RunVulkan(g, splits[1], maxTokens: 8).SelectMany(x => x)];
        Assert.Equal(a, b);
    }

    /// <summary>
    /// A gated delta rule graph (state of <paramref name="stateType"/>) and, per split of the same rows (step sizes), its steps;
    /// the rows' inputs depend only on their position, not on the split.
    /// </summary>
    private static (ComputeGraph Graph, List<Step>[] Splits) DeltaRuleSteps(int Hk, int Hv, int Dk, int Dv, DataType stateType, params int[][] splits)
    {
        var tg = new TG();
        var D = TG.T;
        var qi = tg.InF("q", D, Hk, Dk);
        var ki = tg.InF("k", D, Hk, Dk);
        var vi = tg.InF("v", D, Hv, Dv);
        var gi = tg.InF("g", D, Hv);
        var bi = tg.InF("b", D, Hv);
        var st = tg.State("ssm", stateType, StateKind.Recurrent, Hv, Dv, Dk);
        tg.B.Output("o", tg.B.Emit("GatedDeltaRule", [qi, ki, vi, gi, bi, st], Attributes.From(("scale", 1f / MathF.Sqrt(Dk))), writes: [st])[0]);
        int total = splits[0].Sum();
        var q = Rnd.F(total * Hk * Dk, 1, 1f);
        var k = Rnd.F(total * Hk * Dk, 11, 0.3f);
        var v = Rnd.F(total * Hv * Dv, 21);
        var g = Rnd.F(total * Hv, 31).Select(x => -Math.Abs(x)).ToArray();
        var b = Rnd.F(total * Hv, 41).Select(Math.Abs).ToArray();
        List<Step> Steps(int[] chunks)
        {
            var steps = new List<Step>();
            int t0 = 0;
            foreach (int c in chunks)
            {
                steps.Add(new Step(c, 0, (qi, q[(t0 * Hk * Dk)..((t0 + c) * Hk * Dk)]), (ki, k[(t0 * Hk * Dk)..((t0 + c) * Hk * Dk)]),
                    (vi, v[(t0 * Hv * Dv)..((t0 + c) * Hv * Dv)]), (gi, g[(t0 * Hv)..((t0 + c) * Hv)]), (bi, b[(t0 * Hv)..((t0 + c) * Hv)])));
                t0 += c;
            }

            return steps;
        }

        return (tg.B.Build(), [.. splits.Select(Steps)]);
    }

    /// <summary>
    /// Per-channel decay (Kimi delta attention), the additive rule and time-invariant gates (lightning attention) against the CPU,
    /// also with a 16-bit state.
    /// </summary>
    [Theory]
    [InlineData(true, false, false, 2, 4, 32, 32)]
    [InlineData(true, false, false, 1, 2, 128, 128)]
    [InlineData(false, true, true, 2, 4, 16, 8)]
    [InlineData(true, true, false, 4, 4, 64, 32)]
    [InlineData(false, false, true, 2, 2, 64, 32)]
    [InlineData(true, false, false, 1, 2, 128, 128, "bf16")]
    [InlineData(true, true, false, 4, 4, 64, 32, "f16")]
    [InlineData(false, true, true, 2, 4, 16, 8, "bf16")]
    public void GatedDeltaRuleVariantsAcrossSteps(bool channel, bool additive, bool constantGates, int Hk, int Hv, int Dk, int Dv, string stateType = "f32")
    {
        Gpu.Require();
        var tg = new TG();
        var D = TG.T;
        var qi = tg.InF("q", D, Hk, Dk);
        var ki = tg.InF("k", D, Hk, Dk);
        var vi = tg.InF("v", D, Hv, Dv);
        var gi = constantGates ? tg.WF("g", Rnd.F(Hv, 31).Select(v => -Math.Abs(v)).ToArray(), Hv) : channel ? tg.InF("g", D, Hv, Dk) : tg.InF("g", D, Hv);
        var bi = constantGates ? tg.WF("b", Rnd.F(Hv, 41).Select(Math.Abs).ToArray(), Hv) : tg.InF("b", D, Hv);
        var st = tg.State("ssm", DataType.Get(stateType), StateKind.Recurrent, Hv, Dv, Dk);
        var attributes = Attributes.From(("scale", 1f / MathF.Sqrt(Dk)), ("rule", additive ? "additive" : "delta"));
        tg.B.Output("o", tg.B.Emit("GatedDeltaRule", [qi, ki, vi, gi, bi, st], attributes, writes: [st])[0]);
        int[] chunks = [3, 1, 2, 1];
        var steps = chunks.Select((c, i) =>
        {
            var inputs = new List<(Value V, Array Data)>
            {
                (qi, Rnd.F(c * Hk * Dk, 1 + i, 1f)), (ki, Rnd.F(c * Hk * Dk, 11 + i, 0.3f)), (vi, Rnd.F(c * Hv * Dv, 21 + i)),
            };
            if (!constantGates)
            {
                inputs.Add((gi, Rnd.F(c * Hv * (channel ? Dk : 1), 31 + i, 0.3f).Select(v => -Math.Abs(v)).ToArray()));
                inputs.Add((bi, Rnd.F(c * Hv, 41 + i).Select(Math.Abs).ToArray()));
            }

            return new Step(c, 0, [.. inputs]);
        }).ToList();
        var (atol, rtol) = stateType == "f32" ? (2e-4, 2e-3) : (2e-3, 2e-2);
        Diff.Check("GatedDeltaRule", tg.B.Build(), steps, atol: atol, rtol: rtol, maxTokens: 8,
            what: $"channel={channel} additive={additive} constant={constantGates} Hk={Hk} Hv={Hv} Dk={Dk} Dv={Dv} state={stateType}");
    }
}
