using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Matrix products of NVFP4 weights at the batch sizes of the CUDA provider's FP4 GEMM (<c>gemm_fp4_native.cu</c>, from 9 rows where the
/// device has <c>block_scaled_fp4</c>; other providers and devices run the integer-dot matvecs and the GEMMs on dequantized weights),
/// against the CPU oracle.
/// </summary>
public sealed class Fp4GemmTests
{
    public static IEnumerable<object[]> Cases()
    {
        foreach (var fmt in new[] { "nvfp4", "nvfp4_gs" })
        {
            foreach (var t in new[] { 9, 16, 17, 33, 64, 65, 200, 300 })
            {
                yield return [fmt, t];
            }
        }
    }

    /// <summary>
    /// Activations FP4 represents exactly (E2M1 values times a power of two per 16-value group, each group holding its largest value
    /// and the row's first group the row's maximum 6): the FP4 GEMM's quantization keeps them, so the products match the oracle to f32
    /// rounding (the other paths' f16 tensor-core products of NVFP4_GS weights to about 0.5 %). K = 1,280 has an odd number of 256-value steps (NVFP4 steps then start on either half of a 32-byte sector).
    /// </summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void ExactActivations(string fmt, int t)
    {
        const int K = 1280;
        const int N = 136;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        tg.B.Output("y", tg.B.MatMul(x, tg.RandW("w", DataType.Get(fmt), 1f, N, K)));
        Diff.Check("Fp4Gemm.exact." + fmt, tg.B.Build(), new Step(t, 0, (x, ExactFp4(t, K, 7))), atol: Atol(fmt), rtol: Rtol(fmt), maxTokens: 300,
            what: $"T={t}");
    }

    /// <summary>
    /// <see cref="ExactActivations"/> at row lengths that take each form of <c>quantize_fp4</c> (#1554, <c>Q4N_THREADS</c> /
    /// <c>Q4N_CACHE</c>): 4,096 (128 threads, two groups each kept in registers), 12,288 (256 threads, three groups: the down projection's
    /// input of Qwen3-8B), 20,480 (512 threads, the last round of groups partly past the row) and 40,960 (128 threads reading the row twice).
    /// </summary>
    [Theory]
    [InlineData("nvfp4", 4096)]
    [InlineData("nvfp4_gs", 12288)]
    [InlineData("nvfp4", 20480)]
    [InlineData("nvfp4_gs", 40960)]
    public void ExactActivationsWideRows(string fmt, int k)
    {
        const int N = 136;
        const int T = 33;
        var tg = new TG();
        var x = tg.InF("x", TG.T, k);
        tg.B.Output("y", tg.B.MatMul(x, tg.RandW("w", DataType.Get(fmt), 1f, N, k)));
        double grow = Math.Sqrt(k / 1280.0);
        Diff.Check("Fp4Gemm.wide." + fmt, tg.B.Build(), new Step(T, 0, (x, ExactFp4(T, k, 11))), atol: Atol(fmt) * grow, rtol: Rtol(fmt), maxTokens: 64,
            what: $"K={k}");
    }

    public static IEnumerable<object[]> PlanarCases()
    {
        foreach (var fmt in new[] { "nvfp4", "nvfp4_gs" })
        {
            foreach (var t in new[] { 1, 3, 8, 9, 16, 17, 33, 64, 65, 200, 300 })
            {
                yield return [fmt, t];
            }
        }
    }

    /// <summary>
    /// <see cref="ExactActivations"/> with a row count divisible by 128: on CUDA with <c>block_scaled_fp4</c> the weights are stored in the
    /// planar 128-row groups (<c>WeightRepack.Nvfp4Planar</c>, #1188), read by every tile of the FP4 GEMM (<c>F4_WP</c>, from one row since
    /// #1110) and, gate / up, its dual store. Devices without the FP4 GEMM run up to 8 rows on the integer-dot matvec, which quantizes the
    /// activations to 8 bits per 32 values, which these activations do not survive exactly: up to about 4 % of an output's RMS, so there
    /// the bound adds 8 % of the RMS; a wrong layout or scale is off by the order of the outputs.
    /// </summary>
    [Theory]
    [MemberData(nameof(PlanarCases))]
    public void PlanarWeights(string fmt, int t)
    {
        const int K = 1280;
        const int N = 384;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var type = DataType.Get(fmt);
        tg.B.Output("y", tg.B.MatMul(x, tg.RandW("w", type, 1f, N, K)));
        var gate = tg.B.MatMul(x, tg.RandW("wg", type, 0.2f, 256, K));
        var up = tg.B.MatMul(x, tg.RandW("wu", type, 0.2f, 256, K));
        tg.B.Output("z", tg.B.Mul(tg.B.Silu(gate), up));
        Diff.Check("Fp4Gemm.planar." + fmt, tg.B.Build(), new Step(t, 0, (x, ExactFp4(t, K, 19))), atol: Atol(fmt) * 6, rtol: Rtol(fmt), maxTokens: 300,
            what: $"T={t}", rmsTol: t <= 8 && OtherPathsRmsTol() > 0 ? 8e-2 : OtherPathsRmsTol());
    }

    /// <summary>
    /// The gate / up pair with SiLU · mul in the FP4 GEMM's dual store, on exactly representable activations. T = 9 and 12: the
    /// 16-row decode tile with rows past T, which the CUDA FP4 GEMM does not copy (#1176). T = 24 and 40: the 32-row token tiles of
    /// 17-64 rows (#1237), one with rows past T, two with the second one partly past T.
    /// </summary>
    [Theory]
    [InlineData("nvfp4_gs", 9)]
    [InlineData("nvfp4", 12)]
    [InlineData("nvfp4", 24)]
    [InlineData("nvfp4_gs", 40)]
    [InlineData("nvfp4_gs", 130)]
    [InlineData("nvfp4", 260)]
    public void DualGateUp(string fmt, int t)
    {
        const int K = 1024;
        const int N = 192;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var gate = tg.B.MatMul(x, tg.RandW("wg", DataType.Get(fmt), 0.2f, N, K));
        var up = tg.B.MatMul(x, tg.RandW("wu", DataType.Get(fmt), 0.2f, N, K));
        tg.B.Output("y", tg.B.Mul(tg.B.Silu(gate), up));
        // The product of two outputs: their errors on the other paths' NVFP4_GS products multiply (up to 1.6 at outputs of 30).
        Diff.Check("Fp4Gemm.dual." + fmt, tg.B.Build(), new Step(t, 0, (x, ExactFp4(t, K, 9))), atol: Atol(fmt) * 6, rtol: Rtol(fmt), maxTokens: 300,
            what: $"T={t}");
    }

    /// <summary>
    /// Three products of the same activations (a q / k / v group): on CUDA with <c>block_scaled_fp4</c> one multi-output FP4 launch over
    /// the concatenated weight rows, each block in one member's matrix; exact activations, so every output matches the oracle.
    /// </summary>
    [Theory]
    [InlineData("nvfp4_gs", 16)]
    [InlineData("nvfp4", 64)]
    [InlineData("nvfp4_gs", 200)]
    public void SharedActivations(string fmt, int t)
    {
        const int K = 768;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var type = DataType.Get(fmt);
        tg.B.Output("q", tg.B.MatMul(x, tg.RandW("wq", type, 1f, 512, K)));
        tg.B.Output("k", tg.B.MatMul(x, tg.RandW("wk", type, 1f, 128, K)));
        tg.B.Output("v", tg.B.MatMul(x, tg.RandW("wv", type, 1f, 128, K)));
        Diff.Check("Fp4Gemm.shared." + fmt, tg.B.Build(), new Step(t, 0, (x, ExactFp4(t, K, 13))), atol: Atol(fmt), rtol: Rtol(fmt), maxTokens: 256,
            what: $"T={t}");
    }

    /// <summary>
    /// Prompt batches with more 128 x 128 tiles than SMs: on CUDA with <c>tensor_copies</c> the FP4 GEMM's persistent blocks walk several
    /// tiles each, the copy warp loading a block's next tile under its current one (single, dual gate / up and q / k / v forms; K = 1,280
    /// has NVFP4 steps on either half of a 32-byte sector). Exact activations, so every output matches the oracle.
    /// </summary>
    [Theory]
    [InlineData("nvfp4", "single")]
    [InlineData("nvfp4_gs", "single")]
    [InlineData("nvfp4_gs", "dual")]
    [InlineData("nvfp4", "multi")]
    public void PersistentTiles(string fmt, string form)
    {
        const int T = 2100;
        const int K = 1280;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var type = DataType.Get(fmt);
        double scale = 1;
        switch (form)
        {
            case "single":
                tg.B.Output("y", tg.B.MatMul(x, tg.RandW("w", type, 1f, 2048, K)));
                break;
            case "dual":
                var gate = tg.B.MatMul(x, tg.RandW("wg", type, 0.2f, 1536, K));
                var up = tg.B.MatMul(x, tg.RandW("wu", type, 0.2f, 1536, K));
                tg.B.Output("y", tg.B.Mul(tg.B.Silu(gate), up));
                scale = 6;
                break;
            default:
                tg.B.Output("q", tg.B.MatMul(x, tg.RandW("wq", type, 1f, 1536, K)));
                tg.B.Output("k", tg.B.MatMul(x, tg.RandW("wk", type, 1f, 256, K)));
                tg.B.Output("v", tg.B.MatMul(x, tg.RandW("wv", type, 1f, 256, K)));
                break;
        }

        // The dual form multiplies the products: off the FP4 GEMM, the gate's f16 rounding (up to 0.11 at outputs of 40) times up's values
        // (up to ~150) — 5.4 at an output of 100 on the RTX 4090 (#1230), so there the bound scales with the output's size.
        Diff.Check($"Fp4Gemm.persistent.{form}.{fmt}", tg.B.Build(), new Step(T, 0, (x, ExactFp4(T, K, 17))), atol: Atol(fmt) * scale, rtol: Rtol(fmt),
            maxTokens: T, what: $"{form}, T={T}", rmsTol: form == "dual" ? OtherPathsRmsTol() : 0);
    }

    /// <summary>
    /// Prompt batches on the FP4 GEMM's 256-row tensor-copy tile (#1340: two activation groups per tile, a producer warpgroup). 1,100 rows
    /// over 24 weight tiles (single [1280 → 3072], dual [1280 → 1536] x 2, q / k / v 2048 + 512 + 512) take one round of 256-row tiles
    /// (5 x 24 = 120 blocks) against two of 128-row tiles (9 x 24 = 216) on 170 or 188 SMs, so the lowering picks the 256-row tile; its last
    /// tile ends 76 rows into its first group and its second group lies past the activation buffer. Exact activations, so every output matches
    /// the oracle. "mlp": the dual form storing the down projection's FP4 rows (<c>F4_QOUT</c>) on the same tile, against the oracle as
    /// <see cref="StoredFp4Rows"/>.
    /// </summary>
    [Theory]
    [InlineData("nvfp4", "single")]
    [InlineData("nvfp4_gs", "single")]
    [InlineData("nvfp4_gs", "dual")]
    [InlineData("nvfp4", "multi")]
    [InlineData("nvfp4_gs", "mlp")]
    public void WideTiles(string fmt, string form)
    {
        const int T = 1100;
        const int K = 1280;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var type = DataType.Get(fmt);
        double scale = 1;
        switch (form)
        {
            case "single":
                tg.B.Output("y", tg.B.MatMul(x, tg.RandW("w", type, 1f, 3072, K)));
                break;
            case "dual":
                var gate = tg.B.MatMul(x, tg.RandW("wg", type, 0.2f, 1536, K));
                var up = tg.B.MatMul(x, tg.RandW("wu", type, 0.2f, 1536, K));
                tg.B.Output("y", tg.B.Mul(tg.B.Silu(gate), up));
                scale = 6;
                break;
            case "mlp":
                Gpu.Require();
                var g = tg.B.MatMul(x, tg.RandW("wg", type, 0.2f, 1536, K));
                var u = tg.B.MatMul(x, tg.RandW("wu", type, 0.2f, 1536, K));
                tg.B.Output("y", tg.B.MatMul(tg.B.Mul(tg.B.Silu(g), u), tg.RandW("wd", type, 0.2f, K, 1536)));
                var graph = tg.B.Build();
                Step[] steps = [new Step(T, 0, (x, Rnd.F((long)T * K, 29)))];
                var gpu = Diff.RunVulkan(graph, steps, maxTokens: T)[0];
                var cpu = Diff.RunCpu(graph, steps, maxTokens: T)[0];
                double relative = RelativeL2(gpu, cpu, T * K);
                Assert.True(relative < 0.2, $"{fmt}, T={T}: {relative:E2} (relative L2) away from the oracle");
                return;
            default:
                tg.B.Output("q", tg.B.MatMul(x, tg.RandW("wq", type, 1f, 2048, K)));
                tg.B.Output("k", tg.B.MatMul(x, tg.RandW("wk", type, 1f, 512, K)));
                tg.B.Output("v", tg.B.MatMul(x, tg.RandW("wv", type, 1f, 512, K)));
                break;
        }

        Diff.Check($"Fp4Gemm.wide.{form}.{fmt}", tg.B.Build(), new Step(T, 0, (x, ExactFp4(T, K, 19))), atol: Atol(fmt) * scale, rtol: Rtol(fmt),
            maxTokens: T, what: $"{form}, T={T}", rmsTol: form == "dual" ? OtherPathsRmsTol() : 0);
    }

    /// <summary>
    /// Random activations: the FP4 GEMM quantizes them to E2M1 with an E4M3 scale per 16 values (about 9 % relative error per value,
    /// the W4A4 mode), so the products are about 9 % (relative L2) away from the oracle's; the other paths quantize activations to
    /// 8 bits or none. A wrong scale or layout gives errors of order 1.
    /// </summary>
    [Theory]
    [InlineData("nvfp4", 24)]
    [InlineData("nvfp4_gs", 64)]
    [InlineData("nvfp4_gs", 256)]
    public void RandomActivations(string fmt, int t)
    {
        Gpu.Require();
        const int K = 2048;
        const int N = 256;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        tg.B.Output("y", tg.B.MatMul(x, tg.RandW("w", DataType.Get(fmt), 1f, N, K)));
        var graph = tg.B.Build();
        Step[] steps = [new Step(t, 0, (x, Rnd.F((long)t * K, 3)))];
        var gpu = Diff.RunVulkan(graph, steps, maxTokens: 256)[0];
        var cpu = Diff.RunCpu(graph, steps, maxTokens: 256)[0];
        double error = 0, norm = 0;
        for (int i = 0; i < cpu.Length; i++)
        {
            error += (gpu[i] - (double)cpu[i]) * (gpu[i] - cpu[i]);
            norm += (double)cpu[i] * cpu[i];
        }

        double relative = Math.Sqrt(error / norm);
        Assert.True(relative < 0.15, $"{fmt}, T={t}: {relative:E2} (relative L2) away from the oracle");
    }

    /// <summary>
    /// The residual add and RmsNorm in front of a q / k / v group and a gate / up pair whose every reader is the FP4 GEMM: on CUDA with
    /// <c>block_scaled_fp4</c> the norm writes the FP4 activation rows itself from 17 rows (#1126; below, <c>quantize_fp4</c> fills the same
    /// rows) and skips its f32 rows. Exact activations stay exact under a norm (FP4 coding is invariant to a row's scale), so every output
    /// matches the oracle to f32 rounding; a wrong code, scale or row layout is of order 1. The other paths (no <c>block_scaled_fp4</c>:
    /// Ada, Vulkan, Metal) multiply f16 activations, and the normed rows (divided by their RMS) are not f16 values: their rounding puts the
    /// outputs up to about 1 % of their RMS from the oracle (#1230), so there the bound is <see cref="OtherPathsRmsTol"/> of each output's RMS.
    /// </summary>
    [Theory]
    [InlineData("nvfp4", 12)]
    [InlineData("nvfp4", 40)]
    [InlineData("nvfp4_gs", 130)]
    [InlineData("nvfp4", 300)]
    public void NormWrittenActivations(string fmt, int t)
    {
        const int K = 1280;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var type = DataType.Get(fmt);
        var h = tg.B.RmsNorm(tg.B.Add(x, x), null, 1e-6f);
        tg.B.Output("q", tg.B.MatMul(h, tg.RandW("wq", type, 1f, 512, K)));
        tg.B.Output("k", tg.B.MatMul(h, tg.RandW("wk", type, 1f, 128, K)));
        tg.B.Output("v", tg.B.MatMul(h, tg.RandW("wv", type, 1f, 128, K)));
        var h2 = tg.B.RmsNorm(tg.B.Add(h, h), null, 1e-6f);
        var gate = tg.B.MatMul(h2, tg.RandW("wg", type, 0.2f, 256, K));
        var up = tg.B.MatMul(h2, tg.RandW("wu", type, 0.2f, 256, K));
        tg.B.Output("y", tg.B.Mul(tg.B.Silu(gate), up));
        Diff.Check("Fp4Gemm.norm." + fmt, tg.B.Build(), new Step(t, 0, (x, ExactFp4(t, K, 19))), atol: Atol(fmt) * 6, rtol: Rtol(fmt), maxTokens: 300,
            what: $"T={t}", rmsTol: OtherPathsRmsTol());
    }

    /// <summary>
    /// <see cref="NormWrittenActivations"/> with rows of 4096 values at decode batches (up to the SM count), which the CUDA provider normalizes
    /// in 1024-thread "wide" workgroups. By default those steps keep <c>quantize_fp4</c> (#1126); with <c>SHARPLIGHT_NORM_FP4_WIDE_MIN_ROWS=17</c>
    /// set for the test process the wide norms write the FP4 rows themselves, four threads per 16-value group (<c>fp4_quad</c>, #1209), and this
    /// checks their codes, scales and row layout the same way.
    /// </summary>
    [Theory]
    [InlineData("nvfp4", 24)]
    [InlineData("nvfp4_gs", 64)]
    public void NormWrittenWideRows(string fmt, int t)
    {
        const int K = 4096;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var type = DataType.Get(fmt);
        var h = tg.B.RmsNorm(tg.B.Add(x, x), null, 1e-6f);
        tg.B.Output("q", tg.B.MatMul(h, tg.RandW("wq", type, 1f, 256, K)));
        tg.B.Output("k", tg.B.MatMul(h, tg.RandW("wk", type, 1f, 128, K)));
        var h2 = tg.B.RmsNorm(tg.B.Add(h, h), null, 1e-6f);
        var gate = tg.B.MatMul(h2, tg.RandW("wg", type, 0.2f, 256, K));
        var up = tg.B.MatMul(h2, tg.RandW("wu", type, 0.2f, 256, K));
        tg.B.Output("y", tg.B.Mul(tg.B.Silu(gate), up));
        Diff.Check("Fp4Gemm.normwide." + fmt, tg.B.Build(), new Step(t, 0, (x, ExactFp4(t, K, 29))), atol: Atol(fmt) * 6, rtol: Rtol(fmt), maxTokens: 128,
            what: $"T={t}", rmsTol: OtherPathsRmsTol());
    }

    /// <summary>
    /// A gated MLP (gate / up with SiLU · mul, then down) of NVFP4 weights: on CUDA with <c>block_scaled_fp4</c>, from 65 rows the dual FP4 GEMM
    /// stores the down projection's FP4 activation rows itself (<c>F4_QOUT</c>, then <c>fp4_rescale</c>; #1126) instead of f32 rows that
    /// <c>quantize_fp4</c> converts, as it does at 64 rows. The product's FP4 activations put the result some percent (relative L2) from the
    /// oracle; on the same rows the stored codes (each group coded against its exact scale) must be about as close as quantize_fp4's, while a wrong code, scale
    /// or row layout is of order 1.
    /// </summary>
    [Theory]
    [InlineData("nvfp4_gs", 300)]
    [InlineData("nvfp4", 130)]
    [InlineData("nvfp4_gs", 2100)]
    public void StoredFp4Rows(string fmt, int t)
    {
        Gpu.Require();
        const int K = 1024;
        const int N = 512;
        const int Small = 64;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var type = DataType.Get(fmt);
        var gate = tg.B.MatMul(x, tg.RandW("wg", type, 0.2f, N, K));
        var up = tg.B.MatMul(x, tg.RandW("wu", type, 0.2f, N, K));
        tg.B.Output("y", tg.B.MatMul(tg.B.Mul(tg.B.Silu(gate), up), tg.RandW("wd", type, 0.2f, K, N)));
        var graph = tg.B.Build();
        var data = Rnd.F((long)t * K, 23);
        Step[] steps = [new Step(Small, 0, (x, data[..(Small * K)])), new Step(t, 0, (x, data))];
        var gpu = Diff.RunVulkan(graph, steps, maxTokens: t);
        var cpu = Diff.RunCpu(graph, steps, maxTokens: t);
        double Relative(float[] a, float[] b, int count)
        {
            double error = 0, norm = 0;
            for (int i = 0; i < count; i++)
            {
                error += (a[i] - (double)b[i]) * (a[i] - b[i]);
                norm += (double)b[i] * b[i];
            }

            return Math.Sqrt(error / norm);
        }

        double separate = Relative(gpu[0], cpu[0], Small * K);
        double storedSameRows = Relative(gpu[1], cpu[0], Small * K);
        double stored = Relative(gpu[1], cpu[1], t * K);
        Assert.True(stored < 0.2, $"{fmt}, T={t}: {stored:E2} (relative L2) away from the oracle");
        Assert.True(storedSameRows < separate * 1.1 + 1e-3, $"{fmt}, T={t}: stored rows {storedSameRows:E2} vs quantize_fp4 {separate:E2} from the oracle");
    }

    /// <summary>
    /// A gated MLP of NVFP4 weights (#1572; since #1944 under every matrix precision): on CUDA with <c>block_scaled_fp4</c> the dual FP4 GEMM
    /// stores the SiLU · mul product as bf16 (<c>Y_BF16</c>) at every row count and <c>quantize_fp4</c> codes the down projection's FP4 rows
    /// from it (<c>Q4N_BF16</c>), where the dual GEMM's FP4 row store (<c>F4_QOUT</c>, on from 65 rows since #1476, with <c>quantize_fp4</c>'s
    /// <c>Q4N_EXACT</c> coding at the other steps) does not apply. Steps of 1, 9, 64, 300 and 2,100 rows over the same leading rows: every row
    /// comes out bit for bit alike in each step (batch invariance) and alike under Reduced and Strict (the forms do not depend on the
    /// precision). Child runs with the row store off (<c>SHARPLIGHT_FP4_QSTORE_MIN_ROWS=0</c>) compare the bf16 form with the f32 product
    /// (<c>SHARPLIGHT_FP4_DUAL_BF16=0</c>): as close to the oracle (some percent, relative L2, from the FP4 activations), and different from it
    /// (the bf16 rounding moves some codes; equal outputs would mean the f32 path ran).
    /// </summary>
    [Theory]
    [InlineData("nvfp4_gs")]
    [InlineData("nvfp4")]
    public void Bf16DownInput(string fmt)
    {
        Gpu.RequireCuda();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.BlockScaledFp4), "The device has no block-scaled FP4 matrices.");
        string? child = Environment.GetEnvironmentVariable(DualBf16OutVariable);
        Assert.SkipWhen(child is null && (FeatureToggles.Read("SHARPLIGHT_FP4_DUAL_BF16") is not null || FeatureToggles.Read("SHARPLIGHT_FP4_QSTORE_MIN_ROWS") is not null),
            "SHARPLIGHT_FP4_DUAL_BF16 / SHARPLIGHT_FP4_QSTORE_MIN_ROWS set");
        const int K = 1024;
        const int N = 768;
        const int T = 2100;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var type = DataType.Get(fmt);
        var gate = tg.B.MatMul(x, tg.RandW("wg", type, 0.2f, N, K));
        var up = tg.B.MatMul(x, tg.RandW("wu", type, 0.2f, N, K));
        tg.B.Output("y", tg.B.MatMul(tg.B.Mul(tg.B.Silu(gate), up), tg.RandW("wd", type, 0.2f, K, N)));
        var graph = tg.B.Build();
        var data = Rnd.F((long)T * K, 31);
        int[] sizes = [1, 9, 64, 300, T];
        Step[] steps = [.. sizes.Select(r => new Step(r, 0, (x, data[..(r * K)])))];
        var reduced = Diff.RunVulkan(graph, steps, maxTokens: T, precision: MatrixPrecision.Reduced);
        var strict = Diff.RunVulkan(graph, steps, maxTokens: T, precision: MatrixPrecision.Strict);
        AssertStepsAlike(reduced, strict, sizes, K, fmt);
        if (child is not null)
        {
            File.WriteAllBytes($"{child}.{fmt}", System.Runtime.InteropServices.MemoryMarshal.AsBytes(strict[^1].AsSpan()).ToArray());
            return;
        }

        var cpu = Diff.RunCpu(graph, [steps[^1]], maxTokens: T)[0];
        double fromDefault = RelativeL2(strict[^1], cpu, T * K);
        Assert.True(fromDefault < 0.2, $"{fmt}: {fromDefault:E2} (relative L2) away from the oracle");
        var (bf16, f32) = DualBf16ChildRuns(nameof(Bf16DownInput), fmt, new() { ["SHARPLIGHT_FP4_QSTORE_MIN_ROWS"] = "0" });
        AssertBf16DownInput(bf16!, f32, cpu, T * K, fmt);
    }

    /// <summary>Output rows of every step of <paramref name="reduced"/> as in its last step (batch invariance) and the same as <paramref name="strict"/>'s.</summary>
    private static void AssertStepsAlike(IReadOnlyList<float[]> reduced, IReadOnlyList<float[]> strict, int[] sizes, int k, string fmt)
    {
        for (int s = 0; s < sizes.Length; s++)
        {
            int count = sizes[s] * k;
            int differs = Enumerable.Range(0, count).FirstOrDefault(i => BitConverter.SingleToInt32Bits(reduced[s][i]) != BitConverter.SingleToInt32Bits(strict[s][i]), -1);
            Assert.True(differs < 0, $"{fmt}: output {differs} of the {sizes[s]}-row step differs between Reduced and Strict");
            if (s == sizes.Length - 1)
            {
                break;
            }

            int first = Enumerable.Range(0, count).FirstOrDefault(i => BitConverter.SingleToInt32Bits(reduced[s][i]) != BitConverter.SingleToInt32Bits(reduced[^1][i]), -1);
            Assert.True(first < 0, $"{fmt}: output {first} (row {first / k}) of the {sizes[s]}-row step {reduced[s][Math.Max(first, 0)]} vs {reduced[^1][Math.Max(first, 0)]} in the {sizes[^1]}-row step");
        }
    }

    /// <summary>The bf16 down input's outputs as close to the oracle as the f32 product's, and different from them (the bf16 store ran).</summary>
    private static void AssertBf16DownInput(float[] bf16, float[] f32, float[] cpu, int count, string fmt)
    {
        double fromBf16 = RelativeL2(bf16, cpu, count), fromF32 = RelativeL2(f32, cpu, count);
        int differing = Enumerable.Range(0, count).Count(i => bf16[i] != f32[i]);
        Assert.True(fromBf16 < fromF32 * 1.05 + 1e-3, $"{fmt}: bf16 down input {fromBf16:E3} vs f32 {fromF32:E3} (relative L2 from the oracle)");
        Assert.True(differing > 0, $"{fmt}: the bf16 and f32 down inputs give the same outputs (the bf16 store did not run)");
    }

    /// <summary>Environment variable of the child runs of the bf16 down input tests: the file prefix the last step's outputs go to.</summary>
    private const string DualBf16OutVariable = "SL_TEST_FP4_DUAL_BF16_OUT";

    /// <summary>
    /// Child runs of test <paramref name="method"/> (both formats) with <paramref name="environment"/>, the bf16 store on (default; only with
    /// <paramref name="bf16"/>) and off (<c>SHARPLIGHT_FP4_DUAL_BF16=0</c>); the last step's outputs of format <paramref name="fmt"/> of each.
    /// </summary>
    private static (float[]? Bf16, float[] F32) DualBf16ChildRuns(string method, string fmt, Dictionary<string, string> environment, bool bf16 = true)
    {
        string dir = Path.Combine(Path.GetTempPath(), $"sl-fp4-dual-bf16-{Environment.ProcessId}-{method}-{fmt}");
        Directory.CreateDirectory(dir);
        try
        {
            float[] Run(string name, string? dualBf16)
            {
                var env = new Dictionary<string, string>(environment) { [DualBf16OutVariable] = Path.Combine(dir, name) };
                if (dualBf16 is not null)
                {
                    env["SHARPLIGHT_FP4_DUAL_BF16"] = dualBf16;
                }

                RunChild(method, env);
                return System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(dir, $"{name}.{fmt}"))).ToArray();
            }

            return (bf16 ? Run("bf16", null) : null, Run("f32", "0"));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static void RunChild(string method, Dictionary<string, string> environment)
    {
        string host = Environment.ProcessPath ?? throw new InvalidOperationException("no process path");
        var info = new System.Diagnostics.ProcessStartInfo(host) { RedirectStandardOutput = true, RedirectStandardError = true };
        if (Path.GetFileNameWithoutExtension(host) == "dotnet")
        {
            info.ArgumentList.Add(typeof(Fp4GemmTests).Assembly.Location);
        }

        info.ArgumentList.Add("-method");
        info.ArgumentList.Add($"{typeof(Fp4GemmTests).FullName}.{method}");
        foreach (var (name, value) in environment)
        {
            info.Environment[name] = value;
        }

        using var process = System.Diagnostics.Process.Start(info) ?? throw new InvalidOperationException("child test run did not start");
        var stderr = process.StandardError.ReadToEndAsync(TestContext.Current.CancellationToken);
        string output = process.StandardOutput.ReadToEnd();
        process.WaitForExit();
        Assert.True(process.ExitCode == 0, $"child run failed ({process.ExitCode}):\n{output}\n{stderr.Result}");
        Assert.Contains("Total: 2,", output);
        Assert.Contains("Failed: 0,", output);
    }

    /// <summary>
    /// Cached attention followed by an NVFP4 o projection (the attention's [T, HQ, DV] rows reshaped to [T, HQ · DV]): on CUDA with
    /// <c>block_scaled_fp4</c>, from 65 rows the prompt attention (<c>attn_prefill_native.cu</c>'s <c>FN_F4OUT</c>, then <c>fp4_rescale</c>;
    /// #1276) writes the projection's FP4 activation rows itself instead of f32 rows that <c>quantize_fp4</c> converts, as at 64 rows.
    /// The 64-row step and the longer one start at the same position with the same rows, so their first 64 attention rows agree; there
    /// the codes written by the attention (each group coded against its exact scale) must be about as close to the oracle as
    /// <c>quantize_fp4</c>'s, while a wrong code, scale, row or head layout is of order 1. Head sizes 64 / 128 / 256, f16 and f8e4m3_b32 caches.
    /// </summary>
    [Theory]
    [InlineData(128, "f16", 130)]
    [InlineData(128, "f8e4m3_b32", 300)]
    [InlineData(64, "f16", 300)]
    [InlineData(256, "f8e4m3_b32", 130)]
    public void AttentionWrittenFp4Rows(int d, string cache, int t)
    {
        Gpu.Require();
        const int Hq = 8;
        const int Hkv = 2;
        const int Small = 64;
        const int N = 512;
        var tg = new TG();
        var qi = tg.InF("q", TG.T, Hq, d);
        var ki = tg.InF("k", TG.T, Hkv, d);
        var vi = tg.InF("v", TG.T, Hkv, d);
        var cacheType = DataType.Get(cache);
        var kc = tg.State("kc", cacheType, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, d);
        var vc = tg.State("vc", cacheType, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, d);
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        var o = tg.B.CachedAttention(qi, kc, vc, 1f / MathF.Sqrt(d));
        tg.B.Output("y", tg.B.MatMul(tg.B.Reshape(o, 0, Hq * d), tg.RandW("wo", DataType.Get("nvfp4_gs"), 0.2f, N, Hq * d)));
        var graph = tg.B.Build();
        var q = Rnd.F((long)t * Hq * d, 41);
        var k = Rnd.F((long)t * Hkv * d, 42);
        var v = Rnd.F((long)t * Hkv * d, 43);
        Step[] steps =
        [
            new Step(Small, 0, (qi, q[..(Small * Hq * d)]), (ki, k[..(Small * Hkv * d)]), (vi, v[..(Small * Hkv * d)])),
            new Step(t, 0, (qi, q), (ki, k), (vi, v)),
        ];
        (string Label, int Variants)[] launches = [];
        var gpu = Diff.RunVulkan(graph, steps, maxTokens: t, ctx: t + 64,
            inspect: m => launches = [.. (m.Segments[0] as Sharplight.Cuda.CudaSegment)?.LaunchVariantCounts ?? []]);
        var cpu = Diff.RunCpu(graph, steps, maxTokens: t, ctx: t + 64);
        double separate = RelativeL2(gpu[0], cpu[0], Small * N);
        double writtenSameRows = RelativeL2(gpu[1], cpu[0], Small * N);
        double written = RelativeL2(gpu[1], cpu[1], t * N);
        string what = $"D={d} {cache}, T={t}";
        Assert.True(written < 0.2, $"{what}: {written:E2} (relative L2) away from the oracle");
        Assert.True(writtenSameRows < separate * 1.1 + 1e-3, $"{what}: attention-written rows {writtenSameRows:E2} vs quantize_fp4 {separate:E2} from the oracle");
        if (Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.BlockScaledFp4) && Gpu.Device.EnabledFeatures.Contains(DeviceFeatures.NativeAttention)
            && Sharplight.Shaders.DiagnosticSwitches.AttentionFp4MinRows is null or > 0 && launches.Length > 0)
        {
            Assert.Contains(launches, l => l.Label.StartsWith("attention ", StringComparison.Ordinal) && l.Label.EndsWith(" fp4", StringComparison.Ordinal));
        }
    }

    /// <summary>
    /// Tolerances of the exact-activation checks: tight for NVFP4, the f16 products of NVFP4_GS weights on the other paths (outputs of
    /// thousands of terms of up to 60 that cancel to a few units, off by up to 0.3).
    /// </summary>
    private static double Atol(string fmt) => fmt == "nvfp4_gs" ? 5e-1 : 2e-3;

    /// <inheritdoc cref="Atol"/>
    private static double Rtol(string fmt) => fmt == "nvfp4_gs" ? 1e-2 : 4e-3;

    /// <summary>
    /// The extra bound (fraction of each output's RMS, <c>Diff.Check</c>'s
    /// <c>rmsTol</c>) of checks whose f16 rounding off the FP4 GEMM is not covered by <see cref="Atol"/>: 0 where the device has
    /// <c>block_scaled_fp4</c> (the FP4 GEMM codes the exact activations exactly), else 3 % — the RTX 4090 (CUDA and Vulkan) reaches
    /// 1.1 % (q / k / v of normed rows: 0.07 at RMS 61; their SiLU · mul products: 23 at RMS 2,666; the NVFP4_GS dual store: 10.7 at RMS 991,
    /// #1230), while a wrong code, scale or row layout is of the order of the RMS.
    /// </summary>
    private static double OtherPathsRmsTol()
    {
        Gpu.Require();
        return Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.BlockScaledFp4) ? 0 : 3e-2;
    }

    /// <summary>
    /// A routed expert MLP of NVFP4 expert stacks (gate / up with SiLU · mul, then down per slot, summed over the slots) at batched decode
    /// and prompt sizes: on CUDA with <c>block_scaled_fp4</c> the grouped FP4 GEMM (the gate / up pair as one dual launch), whose FP4
    /// activations put the result about 10 % (relative L2) from the oracle; a wrong routing tile, expert offset or epilogue is of order 1.
    /// 300 tokens put 75 items on each expert: the 128-row routing tiles' rows past 64 (which #1107's grouped GEMM never stored, #1160).
    /// Every stack has N % 128 == 0, so there the stacks are repacked per expert into the planar 128-row groups (#1267): the per-item
    /// integer-dot matvec (12 tokens), the grouped FP4 GEMM's tensor-copy tiles (16 / 32 rows) and its 128-row cp.async tiles read them
    /// from each expert's base.
    /// </summary>
    [Theory]
    [InlineData("nvfp4_gs", 12)]
    [InlineData("nvfp4_gs", 70)]
    [InlineData("nvfp4", 200)]
    [InlineData("nvfp4_gs", 300)]
    public void RoutedExperts(string fmt, int t) => RoutedExpertMlp(fmt, t, weighted: false);

    /// <summary>
    /// <see cref="RoutedExperts"/> with gate / up stacks of N = 192 rows per expert, which stay in the stored blocks (the planar layout
    /// needs N % 128 == 0): the grouped FP4 GEMM's block-reading form, with a weight tile past the expert's last row. The down projection
    /// (K = 192) runs on the decoding kernels.
    /// </summary>
    [Theory]
    [InlineData("nvfp4_gs", 12)]
    [InlineData("nvfp4", 70)]
    [InlineData("nvfp4_gs", 300)]
    public void RoutedExpertsBlocks(string fmt, int t) => RoutedExpertMlp(fmt, t, weighted: false, n: 192);

    /// <summary>
    /// <see cref="RoutedExperts"/> with router weights per (token, slot) multiplying the down product before the slot sum (the MoE block of
    /// Qwen3 and most routed models): on CUDA with <c>block_scaled_fp4</c> the down projection runs on the grouped FP4 GEMM with the
    /// weights in its store (<c>NM_EPI1</c>), not on gemm_cm2.
    /// </summary>
    [Theory]
    [InlineData("nvfp4_gs", 12)]
    [InlineData("nvfp4_gs", 70)]
    [InlineData("nvfp4", 200)]
    public void WeightedRoutedExperts(string fmt, int t) => RoutedExpertMlp(fmt, t, weighted: true);

    /// <summary>
    /// <see cref="WeightedRoutedExperts"/> whose slot sum feeds a residual Add + RmsNorm (the next layer's input norm): that fused group sums
    /// the slots itself, and on CUDA with <c>block_scaled_fp4</c> the grouped FP4 down projection stores its per-item rows as bf16 (<c>Y_BF16</c>,
    /// #1354) for every batch above the per-item matvecs, at 12 (16-row routing tiles), 70 (32-row) and 300 tokens (the 128-row tile, with tensor
    /// copies). A wrong bf16 word (row, slot or half) is of order 1 against the oracle; bf16 rounding moves the products by about 2^-9.
    /// </summary>
    [Theory]
    [InlineData("nvfp4_gs", 12)]
    [InlineData("nvfp4", 70)]
    [InlineData("nvfp4_gs", 300)]
    public void RoutedExpertsIntoResidualNorm(string fmt, int t)
    {
        Gpu.Require();
        const int K = 512;
        var (graph, x, ids, routeWeights) = RoutedExpertGraph(fmt, weighted: true, residualNorm: true);
        var step = RoutedExpertStep(t, x, ids, routeWeights);
        var residual = graph.Inputs.Single(v => v.Name == "res");
        step = step.With((residual, Rnd.F(Math.Max(t, 200L) * K, 7)[..(t * K)]));
        var gpu = Diff.RunVulkan(graph, [step], maxTokens: Math.Max(256, t))[0];
        var cpu = Diff.RunCpu(graph, [step], maxTokens: Math.Max(256, t))[0];
        double relative = RelativeL2(gpu, cpu, cpu.Length);
        TestContext.Current.TestOutputHelper?.WriteLine($"{fmt}, T={t}: {relative:E3} (relative L2) from the oracle");
        Assert.True(relative < 0.2, $"{fmt}, T={t}: {relative:E2} (relative L2) away from the oracle");
    }

    private static void RoutedExpertMlp(string fmt, int t, bool weighted, int n = 256)
    {
        Gpu.Require();
        var (graph, x, ids, routeWeights) = RoutedExpertGraph(fmt, weighted, n);
        var steps = new[] { RoutedExpertStep(t, x, ids, routeWeights) };
        var gpu = Diff.RunVulkan(graph, steps, maxTokens: Math.Max(256, t))[0];
        var cpu = Diff.RunCpu(graph, steps, maxTokens: Math.Max(256, t))[0];
        double relative = RelativeL2(gpu, cpu, cpu.Length);
        Assert.True(relative < 0.2, $"{fmt}, T={t}: {relative:E2} (relative L2) away from the oracle");
    }

    /// <summary>
    /// The weighted routed expert MLP of <see cref="WeightedRoutedExperts"/> at decode-like steps: on CUDA with <c>block_scaled_fp4</c> the
    /// grouped FP4 GEMM's 16-row routing tiles hold 2-12 rows of an expert, and the tile rows past the routing tile's rows are not copied
    /// (#1688), so their shared memory holds whatever an earlier tile or step left there. Each output row depends on its own activation row
    /// only, so every token's row must match bit for bit the same token's row in a step of 48 tokens. Runs the persistent tensor-copy form by
    /// default; <c>SHARPLIGHT_NATIVE_FP4_MOE_TMA=0</c> runs the block-per-tile form.
    /// </summary>
    [Theory]
    [InlineData("nvfp4")]
    [InlineData("nvfp4_gs")]
    public void RoutedExpertRowsMatchAcrossSteps(string fmt)
    {
        Gpu.Require();
        const int K = 512;
        const int T = 48;
        var (graph, x, ids, routeWeights) = RoutedExpertGraph(fmt, weighted: true);
        int[] counts = [10, 13, 20, 40];
        var steps = counts.Select(t => RoutedExpertStep(t, x, ids, routeWeights)).Append(RoutedExpertStep(T, x, ids, routeWeights)).ToArray();
        var outputs = Diff.RunVulkan(graph, steps, maxTokens: 256);
        var full = outputs[counts.Length];
        for (int s = 0; s < counts.Length; s++)
        {
            for (int i = 0; i < counts[s] * K; i++)
            {
                if (BitConverter.SingleToInt32Bits(outputs[s][i]) != BitConverter.SingleToInt32Bits(full[i]))
                {
                    Assert.Fail($"{fmt}: {counts[s]}-token step, row {i / K}, column {i % K}: {outputs[s][i]:R} vs {full[i]:R} in the {T}-token step");
                }
            }
        }
    }

    /// <summary>
    /// <see cref="WeightedRoutedExperts"/> at 160 items per expert, where on CUDA with <c>block_scaled_fp4</c> the grouped dual gate / up FP4
    /// GEMM (128-row routing tiles) stores the down projection's FP4 rows itself, one per item (<c>F4_QOUT</c> with
    /// <c>F4_MOE</c>, then <c>fp4_rescale</c>; #1160), instead of f32 rows that <c>quantize_fp4</c> converts, as it does for the same tokens in a
    /// step of 10 items per expert. On those tokens the stored codes must be about as close to the oracle as quantize_fp4's; a wrong code,
    /// scale or item row is of order 1. The store is off by default (it measured slower) and needs the routing tiles'
    /// tensor-copy form, so the test runs with <c>SHARPLIGHT_NATIVE_FP4_MOE_QSTORE=128</c> (or any value up to 160) and
    /// <c>SHARPLIGHT_NATIVE_FP4_MOE_TMA=128</c> only.
    /// </summary>
    [Theory]
    [InlineData("nvfp4")]
    [InlineData("nvfp4_gs")]
    public void RoutedExpertsStoreFp4Rows(string fmt)
    {
        Gpu.Require();
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.NativeFp4MoeStorePerExpert is > 0 and <= 160 && Sharplight.Shaders.DiagnosticSwitches.NativeFp4MoeTma >= 128,
            "the FP4 row store is off (SHARPLIGHT_NATIVE_FP4_MOE_QSTORE, SHARPLIGHT_NATIVE_FP4_MOE_TMA)");
        const int K = 512;
        const int Small = 40;
        const int T = 640;
        var (graph, x, ids, routeWeights) = RoutedExpertGraph(fmt, weighted: true);
        var big = RoutedExpertStep(T, x, ids, routeWeights);
        var small = RoutedExpertStep(Small, x, ids, routeWeights);
        Step[] steps = [small, big];
        var gpu = Diff.RunVulkan(graph, steps, maxTokens: T);
        var cpu = Diff.RunCpu(graph, steps, maxTokens: T);
        double separate = RelativeL2(gpu[0], cpu[0], Small * K);
        double storedSameRows = RelativeL2(gpu[1], cpu[0], Small * K);
        double stored = RelativeL2(gpu[1], cpu[1], T * K);
        Assert.True(stored < 0.2, $"{fmt}, T={T}: {stored:E2} (relative L2) away from the oracle");
        Assert.True(storedSameRows < separate * 1.1 + 1e-3, $"{fmt}: stored rows {storedSameRows:E2} vs quantize_fp4 {separate:E2} from the oracle");
    }

    /// <summary>
    /// The weighted routed expert MLP of <see cref="WeightedRoutedExperts"/> (#1840; since #1944 under every matrix precision; the expert-grouped
    /// <see cref="Bf16DownInput"/>): on CUDA with <c>block_scaled_fp4</c> the grouped dual gate / up FP4 GEMM stores the per-item SiLU · mul rows
    /// as bf16 (<c>Y_BF16</c> with <c>DUAL</c> and <c>F4_MOE</c>) at every batch it serves and <c>quantize_fp4</c> codes the down projection's
    /// per-item FP4 rows from them (<c>Q4N_BF16</c>). Steps of 10, 40, 300 and 640 tokens (20-1,280 items: 16-, 32- and 128-row routing tiles)
    /// over the same leading tokens: every token's row comes out bit for bit alike in each step (batch invariance) and alike under Reduced and
    /// Strict; against a child run with the f32 product (<c>SHARPLIGHT_FP4_DUAL_BF16=0</c>) as close to the oracle, and different from it
    /// (equal outputs would mean the f32 path ran). Skips when the grouped FP4 row store is on (<c>SHARPLIGHT_NATIVE_FP4_MOE_QSTORE</c>),
    /// which takes precedence.
    /// </summary>
    [Theory]
    [InlineData("nvfp4")]
    [InlineData("nvfp4_gs")]
    public void RoutedExpertsBf16DownInput(string fmt)
    {
        Gpu.RequireCuda();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.BlockScaledFp4), "The device has no block-scaled FP4 matrices.");
        string? child = Environment.GetEnvironmentVariable(DualBf16OutVariable);
        Assert.SkipWhen((child is null && FeatureToggles.Read("SHARPLIGHT_FP4_DUAL_BF16") is not null) || Sharplight.Shaders.DiagnosticSwitches.NativeFp4MoeStorePerExpert is > 0,
            "SHARPLIGHT_FP4_DUAL_BF16 / SHARPLIGHT_NATIVE_FP4_MOE_QSTORE set");
        const int K = 512;
        const int T = 640;
        var (graph, x, ids, routeWeights) = RoutedExpertGraph(fmt, weighted: true);
        int[] counts = [10, 40, 300, T];
        Step[] steps = [.. counts.Select(t => RoutedExpertStep(t, x, ids, routeWeights))];
        var reduced = Diff.RunVulkan(graph, steps, maxTokens: T, precision: MatrixPrecision.Reduced);
        var strict = Diff.RunVulkan(graph, steps, maxTokens: T, precision: MatrixPrecision.Strict);
        AssertStepsAlike(reduced, strict, counts, K, fmt);
        if (child is not null)
        {
            File.WriteAllBytes($"{child}.{fmt}", System.Runtime.InteropServices.MemoryMarshal.AsBytes(strict[^1].AsSpan()).ToArray());
            return;
        }

        var cpu = Diff.RunCpu(graph, [steps[^1]], maxTokens: T)[0];
        var (_, f32) = DualBf16ChildRuns(nameof(RoutedExpertsBf16DownInput), fmt, [], bf16: false);
        AssertBf16DownInput(strict[^1], f32, cpu, T * K, fmt);
    }

    /// <summary>
    /// The routed expert MLP of <see cref="RoutedExperts"/>: K = 512, N = <paramref name="n"/> (256), 8 experts, 2 slots, with router weights
    /// multiplying the down product when <paramref name="weighted"/>; with <paramref name="residualNorm"/> the output is
    /// <c>RmsNorm(res + slot sum)</c> over a residual input <c>res</c> [T, K].
    /// </summary>
    private static (Sharplight.Graph.ComputeGraph Graph, Sharplight.Graph.Value X, Sharplight.Graph.Value Ids, Sharplight.Graph.Value? RouteWeights) RoutedExpertGraph(string fmt, bool weighted, int n = 256,
        bool residualNorm = false)
    {
        const int K = 512;
        int N = n;
        const int Experts = 8;
        const int Slots = 2;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var ids = tg.In("ids", DataType.I32, TG.T, Slots);
        var type = DataType.Get(fmt);
        var gate = tg.B.Emit1("MatMulId", [x, tg.RandW("wg", type, 0.2f, Experts, N, K), ids]);
        var up = tg.B.Emit1("MatMulId", [x, tg.RandW("wu", type, 0.2f, Experts, N, K), ids]);
        var h = tg.B.Mul(tg.B.Silu(gate), up);
        var down = tg.B.Emit1("MatMulId", [h, tg.RandW("wd", type, 0.2f, Experts, K, N), ids]);
        var routeWeights = weighted ? tg.InF("rw", TG.T, Slots, 1) : null;
        if (routeWeights is not null)
        {
            down = tg.B.Mul(down, routeWeights);
        }

        var sum = tg.B.Reshape(tg.B.Emit1("ReduceSum", [tg.B.Permute(down, 0, 2, 1)]), 0, K);
        if (residualNorm)
        {
            var residual = tg.InF("res", TG.T, K);
            sum = tg.B.RmsNorm(tg.B.Add(residual, sum), tg.RandW("nw", DataType.F32, 1f, K), 1e-6f);
        }

        tg.B.Output("y", sum);
        return (tg.B.Build(), x, ids, routeWeights);
    }

    /// <summary>
    /// A step of <paramref name="t"/> tokens of <see cref="RoutedExpertGraph"/>: token r routes to experts r % 8 and a second one, its inputs
    /// depend on r only (so a shorter step holds the first tokens of a longer one).
    /// </summary>
    private static Step RoutedExpertStep(int t, Sharplight.Graph.Value x, Sharplight.Graph.Value ids, Sharplight.Graph.Value? routeWeights)
    {
        const int K = 512;
        const int Experts = 8;
        const int Slots = 2;
        var routes = new int[t * Slots];
        for (int r = 0; r < t; r++)
        {
            routes[r * Slots] = r % Experts;
            routes[r * Slots + 1] = (r * 3 + 1) % Experts == r % Experts ? (r + 1) % Experts : (r * 3 + 1) % Experts;
        }

        var data = Rnd.F(Math.Max(t, 200L) * K, 5)[..(t * K)];
        return routeWeights is null
            ? new Step(t, 0, (x, data), (ids, routes))
            : new Step(t, 0, (x, data), (ids, routes), (routeWeights, Rnd.F(Math.Max(t, 200L) * Slots, 6)[..(t * Slots)].Select(v => 0.25f + Math.Abs(v)).ToArray()));
    }

    private static double RelativeL2(float[] a, float[] b, int count)
    {
        double error = 0, norm = 0;
        for (int i = 0; i < count; i++)
        {
            error += (a[i] - (double)b[i]) * (a[i] - b[i]);
            norm += (double)b[i] * b[i];
        }

        return Math.Sqrt(error / norm);
    }

    /// <summary>
    /// [<paramref name="rows"/>, <paramref name="k"/>] activations that NVFP4 quantization per 16 values keeps exactly: each group is
    /// E2M1 values times 2^-j (j from 0 to 3, 0 in the row's first group) and holds ±6 · 2^-j.
    /// </summary>
    private static float[] ExactFp4(int rows, int k, int seed)
    {
        float[] magnitudes = [0f, 0.5f, 1f, 1.5f, 2f, 3f, 4f, 6f];
        var rng = new Random(seed);
        var data = new float[rows * k];
        for (int r = 0; r < rows; r++)
        {
            for (int g = 0; g < k / 16; g++)
            {
                float scale = MathF.ScaleB(1f, g == 0 ? 0 : -rng.Next(4));
                int peak = rng.Next(16);
                for (int i = 0; i < 16; i++)
                {
                    float m = i == peak ? 6f : magnitudes[rng.Next(8)];
                    data[r * k + g * 16 + i] = (rng.Next(2) == 0 ? m : -m) * scale;
                }
            }
        }

        return data;
    }
}
