using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Batch invariance of dense NVFP4 products where the device has the FP4 GEMM (#1110; CUDA with <c>block_scaled_fp4</c>): a decoder layer's
/// matmuls — q / k / v sharing a normed x, the gate / up pair with SiLU · mul and the down projection reading its product — compute every
/// row of a step bit for bit as a step of that row alone, at every row count, as serving needs (one request's rows batched with others'
/// must give its single-request text). Until #1110 single rows to 8 rows ran the integer-dot matvec with 8-bit activations (W4A8) and
/// 9 rows on the FP4 GEMM with FP4 activations (W4A4), and from 65 rows the dual gate / up GEMM stored the down projection's FP4 rows
/// itself (<c>F4_QOUT</c>), coded differently from <c>quantize_fp4</c>: Qwen3-8B-FP4 served 0 of 16 batched greedy texts as the
/// single-request ones. Since #1476 the store is on again from 65 rows and every other step codes the down projection's rows as it does
/// (<c>quantize_fp4</c>'s <c>Q4N_EXACT</c>): the 65-row and larger steps here run the store, the smaller ones the exact coding. Row counts cover the FP4 GEMM's decode tiles (16, 32, 64 rows), its prompt tiles (128 and, past 256 rows, the
/// wide 256-row tile) and the norm-written FP4 rows (above the SM count). K = 4096 puts the norms of steps up to the SM count on their
/// 1024-thread form and larger steps on the 256-thread one, whose sums differed in the last bit until #1453 (every weight format; the row's
/// FP4 global scale then moved by an ulp); the 256-thread form now sums in the wide form's order.
/// </summary>
public sealed class Fp4BatchInvarianceTests
{
    [Theory]
    [InlineData("nvfp4_gs", 1024)]
    [InlineData("nvfp4", 1024)]
    [InlineData("nvfp4_gs", 4096)]
    public void LayerRowsMatchSingleRows(string fmt, int k)
    {
        Gpu.RequireCuda();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.BlockScaledFp4),
            "No FP4 GEMM on this device (other paths take 1-8 rows with 8-bit activations).");
        const int Rows = 300;
        const int Inner = 1024;
        var tg = new TG();
        var type = DataType.Get(fmt);
        var x = tg.InF("x", TG.T, k);
        var h = tg.B.RmsNorm(tg.B.Add(x, x), tg.WF("g1", Rnd.F(k, 21, 0.5f), k), 1e-6f);
        tg.B.Output("q", tg.B.MatMul(h, tg.RandW("wq", type, 1f, 1024, k)));
        tg.B.Output("k", tg.B.MatMul(h, tg.RandW("wk", type, 1f, 256, k)));
        tg.B.Output("v", tg.B.MatMul(h, tg.RandW("wv", type, 1f, 256, k)));
        var h2 = tg.B.RmsNorm(tg.B.Add(h, x), tg.WF("g2", Rnd.F(k, 22, 0.5f), k), 1e-6f);
        var gate = tg.B.MatMul(h2, tg.RandW("wg", type, 0.2f, Inner, k));
        var up = tg.B.MatMul(h2, tg.RandW("wu", type, 0.2f, Inner, k));
        tg.B.Output("y", tg.B.MatMul(tg.B.Mul(tg.B.Silu(gate), up), tg.RandW("wd", type, 0.2f, k, Inner)));
        var graph = tg.B.Build();
        var data = Rnd.F((long)Rows * k, 11);
        int[] counts = [2, 8, 9, 16, 17, 33, 64, 65, 129, 200, Rows];
        var steps = new List<Step>();
        for (int r = 0; r < Rows; r++)
        {
            steps.Add(new Step(1, 0, (x, data[(r * k)..((r + 1) * k)])));
        }

        foreach (int t in counts)
        {
            steps.Add(new Step(t, 0, (x, data[..(t * k)])));
        }

        var outputs = Diff.RunVulkan(graph, steps, maxTokens: Rows);
        int[] widths = [1024, 256, 256, k];
        for (int s = 0; s < counts.Length; s++)
        {
            int t = counts[s];
            var batched = outputs[Rows + s];
            int batchedBase = 0, singleBase = 0;
            for (int o = 0; o < widths.Length; o++)
            {
                int width = widths[o];
                for (int r = 0; r < t; r++)
                {
                    var single = outputs[r];
                    for (int i = 0; i < width; i++)
                    {
                        float b = batched[batchedBase + r * width + i], one = single[singleBase + i];
                        if (BitConverter.SingleToInt32Bits(b) != BitConverter.SingleToInt32Bits(one))
                        {
                            Assert.Fail($"{fmt}, K={k}: {t}-row step, output {o}, row {r}, column {i}: {b:R} vs {one:R} in a single-row step");
                        }
                    }
                }

                batchedBase += t * width;
                singleBase += width;
            }
        }
    }

    /// <summary>
    /// The FP4 GEMM's stream-K tail (#1961, <c>F4_SK</c>): at 2,048 rows the 256-row tiles of a [1024 → 3072] product (single, with the
    /// residual add of a fused <c>[Add]+RmsNorm</c> (<c>F4_RES</c>), and the q / k / v group 2048 + 512 + 512 as one multi-output launch) and
    /// of the dual gate / up [1024 → 1536] x 2 storing the down projection's FP4 rows (<c>F4_QOUT</c>) are 8 x 24 = 192 tiles: one round and
    /// 22 (170 SMs) or 4 (188 SMs) tiles, so the persistent blocks split the K steps of the last tiles between neighbours, the second
    /// block continuing from the first one's f32 partial. Every row of the 2,048-row step must come out bit for bit as in a 1,024-row step
    /// over the same rows (4 x 24 = 96 whole tiles, one round; from 768 rows both steps add the residual in the GEMM's store on the bf16
    /// residual stream, which smaller steps do in the norm), as without the split.
    /// </summary>
    [Theory]
    [InlineData("nvfp4_gs")]
    [InlineData("nvfp4")]
    public void StreamKRowsMatchSmallerSteps(string fmt)
    {
        Gpu.RequireCuda();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.BlockScaledFp4), "No FP4 GEMM on this device.");
        const int K = 1024;
        const int Rows = 2048;
        const int Chunk = 1024;
        var tg = new TG();
        var type = DataType.Get(fmt);
        var x = tg.InF("x", TG.T, K);
        var r = tg.InF("r", TG.T, 3072);
        var h = tg.B.RmsNorm(tg.B.Add(x, x), tg.WF("g1", Rnd.F(K, 31, 0.5f), K), 1e-6f);
        tg.B.Output("q", tg.B.MatMul(h, tg.RandW("wq", type, 1f, 2048, K)));
        tg.B.Output("k", tg.B.MatMul(h, tg.RandW("wk", type, 1f, 512, K)));
        tg.B.Output("v", tg.B.MatMul(h, tg.RandW("wv", type, 1f, 512, K)));
        tg.B.Output("o", tg.B.RmsNorm(tg.B.Add(r, tg.B.MatMul(x, tg.RandW("wo", type, 0.2f, 3072, K))), tg.WF("g2", Rnd.F(3072, 32, 0.5f), 3072), 1e-6f));
        var gate = tg.B.MatMul(h, tg.RandW("wg", type, 0.2f, 1536, K));
        var up = tg.B.MatMul(h, tg.RandW("wu", type, 0.2f, 1536, K));
        tg.B.Output("y", tg.B.MatMul(tg.B.Mul(tg.B.Silu(gate), up), tg.RandW("wd", type, 0.2f, K, 1536)));
        var graph = tg.B.Build();
        var xd = Rnd.F((long)Rows * K, 33);
        var rd = Rnd.F((long)Rows * 3072, 34);
        var steps = new List<Step> { new(Rows, 0, (x, xd), (r, rd)) };
        for (int c = 0; c < Rows; c += Chunk)
        {
            int t = Math.Min(Chunk, Rows - c);
            steps.Add(new Step(t, 0, (x, xd[(c * K)..((c + t) * K)]), (r, rd[(c * 3072)..((c + t) * 3072)])));
        }

        var outputs = Diff.RunVulkan(graph, steps, maxTokens: Rows);
        int[] widths = [2048, 512, 512, 3072, K];
        var whole = outputs[0];
        for (int s = 1; s < steps.Count; s++)
        {
            int first = (s - 1) * Chunk, t = (int)steps[s].T;
            int wholeBase = 0, chunkBase = 0;
            for (int o = 0; o < widths.Length; o++)
            {
                int width = widths[o];
                for (int row = 0; row < t; row++)
                {
                    for (int i = 0; i < width; i++)
                    {
                        float a = whole[wholeBase + (first + row) * width + i], b = outputs[s][chunkBase + row * width + i];
                        if (BitConverter.SingleToInt32Bits(a) != BitConverter.SingleToInt32Bits(b))
                        {
                            Assert.Fail($"{fmt}: output {o}, row {first + row}, column {i}: {a:R} in the {Rows}-row step vs {b:R} in a {t}-row step");
                        }
                    }
                }

                wholeBase += Rows * width;
                chunkBase += t * width;
            }
        }
    }

    /// <summary>
    /// Cached prompt attention followed by an NVFP4 o projection (the attention's [T, HQ, DV] rows reshaped to [T, HQ · DV]; #1900): from 65
    /// rows the attention writes the projection's FP4 rows itself (<c>attn_prefill_native.cu</c>'s <c>FN_F4OUT</c>, then <c>fp4_rescale</c>;
    /// #1276), smaller steps quantize its f32 rows. Since #1900 both code each group in <c>f4n_qerr</c>'s arithmetic (the other steps run
    /// <c>quantize_fp4</c>'s <c>Q4N_EXACT</c>), so a row's FP4 codes, and its products, do not depend on the step — in plain and in
    /// batch-invariant compiles (where the store was off before). A sliding window of one key makes every attention form give a row
    /// exactly its own value row (steps up to 64 rows run split-K decoding, larger ones the prompt kernel, whose sums differ otherwise:
    /// #1453), so every step starting at position 0 must give its rows bit for bit as the longest step does. Before #1900 (plain
    /// <c>quantize_fp4</c> below 65 rows) the 64-row step's products differed in most rows.
    /// </summary>
    [Theory]
    [InlineData(128, "f16", false)]
    [InlineData(128, "f16", true)]
    [InlineData(64, "f8e4m3_b32", true)]
    public void AttentionWrittenFp4RowsMatchSmallerSteps(int d, string cache, bool batchInvariant)
    {
        Gpu.RequireCuda();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.BlockScaledFp4) && Gpu.Device.EnabledFeatures.Contains(DeviceFeatures.NativeAttention),
            "No FP4 GEMM or native prompt attention on this device (no attention-written FP4 rows).");
        Assert.SkipWhen(Sharplight.Shaders.DiagnosticSwitches.AttentionFp4MinRows is <= 0, "SHARPLIGHT_ATTN_FP4_MIN_ROWS=0 turns the store off.");
        const int Hq = 8;
        const int Hkv = 2;
        const int N = 512;
        const int Rows = 300;
        var tg = new TG();
        var qi = tg.InF("q", TG.T, Hq, d);
        var ki = tg.InF("k", TG.T, Hkv, d);
        var vi = tg.InF("v", TG.T, Hkv, d);
        var cacheType = DataType.Get(cache);
        var kc = tg.State("kc", cacheType, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, d);
        var vc = tg.State("vc", cacheType, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, d);
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        tg.B.RuntimeScalar(WellKnown.PastScalar);
        var o = tg.B.Emit1("CachedAttention", [qi, kc, vc], Attributes.From(("scale", 1f / MathF.Sqrt(d)), ("offset", WellKnown.PastScalar), ("window", 1)));
        tg.B.Output("y", tg.B.MatMul(tg.B.Reshape(o, 0, Hq * d), tg.RandW("wo", DataType.Get("nvfp4_gs"), 0.2f, N, Hq * d)));
        var graph = tg.B.Build();
        var q = Rnd.F((long)Rows * Hq * d, 51);
        var k = Rnd.F((long)Rows * Hkv * d, 52);
        var v = Rnd.F((long)Rows * Hkv * d, 53);
        int[] counts = [9, 33, 64, 65, 130, Rows];
        var steps = counts.Select(t => new Step(t, 0, (qi, q[..(t * Hq * d)]), (ki, k[..(t * Hkv * d)]), (vi, v[..(t * Hkv * d)]))).ToArray();
        (string Label, int Variants)[] launches = [];
        var outputs = Diff.RunVulkan(graph, steps, maxTokens: Rows, ctx: Rows + 64, batchInvariant: batchInvariant,
            inspect: m => launches = [.. (m.Segments[0] as Sharplight.Cuda.CudaSegment)?.LaunchVariantCounts ?? []]);
        Assert.Contains(launches, l => l.Label.StartsWith("attention ", StringComparison.Ordinal) && l.Label.EndsWith(" fp4", StringComparison.Ordinal));
        var longest = outputs[^1];
        var failures = new List<string>();
        for (int s = 0; s < counts.Length - 1; s++)
        {
            int differing = 0;
            int firstRow = -1;
            for (int i = 0; i < counts[s] * N; i++)
            {
                if (BitConverter.SingleToInt32Bits(outputs[s][i]) != BitConverter.SingleToInt32Bits(longest[i]))
                {
                    differing++;
                    firstRow = firstRow < 0 ? i / N : firstRow;
                }
            }

            if (differing > 0)
            {
                failures.Add($"{differing} of {counts[s] * N} outputs of the {counts[s]}-row step differ from the {Rows}-row step's (first in row {firstRow})");
            }
        }

        Assert.True(failures.Count == 0, $"D={d} {cache}, batch-invariant {batchInvariant}: {string.Join("; ", failures)}");
    }
}
