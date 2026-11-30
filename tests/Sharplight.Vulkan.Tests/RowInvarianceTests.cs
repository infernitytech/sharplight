using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// <see cref="Runtime.CompileOptions.RowInvariantRows"/>: a step of up to that many activation rows must compute every row
/// bit-identically to a step of that row alone, as speculative verification needs (its rows must reproduce plain decoding).
/// Matmuls over every weight format family (f32 matvec formats, the IQ codebook formats, the integer-dot formats whose single rows take the f32 matvec
/// or the integer-dot matvec, block FP8) and widths that put few-row batches on the int-dot matvec or the skinny GEMM,
/// single, as fused gate / up pairs and as projections sharing x (q / k / v), and expert-indexed (MoE) matmuls; rows 2-4 against single-row steps over the same rows.
/// The f32 matvec writes its sums as an explicit chain of fused multiply-adds, so its variants agree by construction. So does
/// the integer-dot matvec of the formats whose single rows take it (K-quants, <c>MQ_FMA_CHAIN</c> in <c>mmvq.slang</c>); left
/// to the driver, its variants that split K over several subgroups contracted differently (q4_k / q5_k [2048→48], q6_k
/// [5120→1024]); and the RTX 4090's Vulkan driver contracted even the plain single-row expression differently from the explicit
/// form, so SPIR-V plain compiles take <c>MQ_FMA_CHAIN</c> too (#102).
/// </summary>
public sealed class RowInvarianceTests
{
    public static IEnumerable<object[]> Cases()
    {
        foreach (var fmt in new[] { "f32", "f16", "bf16", "q8_0", "q4_k", "q5_k", "q6_k", "f8e4m3_b128", "iq1_s", "iq2_xxs", "iq3_xxs", "iq4_nl", "iq4_xs" })
        {
            foreach (var (k, n) in new[] { (1024, 4096), (512, 1024), (2048, 48), (5120, 1101) })
            {
                yield return [fmt, k, n];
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
        Check(tg, x, k);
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
        Check(tg, x, k);
    }

    /// <summary>Shapes for <see cref="SharedInputMatMul"/>: K and the widths of two or three projections of one x.</summary>
    public static IEnumerable<object[]> SharedInputCases()
    {
        foreach (var fmt in new[] { "f32", "f16", "bf16", "q8_0", "f8e4m3_b128" })
        {
            foreach (var (k, widths) in new[] { (5120, "4096,1024,1024"), (2048, "2048,1101"), (1024, "1024,512,256"), (5120, "10240,6144") })
            {
                yield return [fmt, k, widths];
            }
        }
    }

    /// <summary>
    /// Projections sharing x (q / k / v), which single rows and the row-invariant buckets run as one multi-output split-K matvec
    /// (<c>matvec_sk_multi</c>, #156): each member's rows of 2-8-row (q8_0: 2-4) steps equal its single-row steps, with members at 8 and at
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

        Check(tg, x, k, rows: fmt == "q8_0" ? 4 : 8, widths: n);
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

        Check(tg, x, k, widths: n);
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
        Check(tg, x, K);
    }

    /// <summary>Shapes for <see cref="KQuantMatMul"/>: the formats whose single rows take the integer-dot matvec, at widths of every int-dot layout.</summary>
    public static IEnumerable<object[]> KQuantCases()
    {
        foreach (var fmt in new[] { "q4_k", "q5_k", "q6_k" })
        {
            foreach (var (k, n) in new[] { (256, 64), (2048, 48), (2048, 256), (1024, 1536), (4096, 4096), (5120, 1024), (3072, 8192), (12288, 512) })
            {
                yield return [fmt, k, n];
            }
        }
    }

    /// <summary>
    /// K-quant weights (integer-dot matvec at every row count, K split over one to four subgroups): rows of 2-4-row steps equal
    /// single-row steps, and on NVIDIA (Vulkan and CUDA) both equal the single-row steps of a plain compile (what decoding
    /// without speculation computes), bit for bit. The explicit Vulkan sum is the one the NVIDIA driver makes of the plain
    /// expression (CUDA keeps the plain sums, which NVRTC contracts alike in every variant); Mesa RADV contracts the plain kernel
    /// otherwise, so there speculative output on K-quant weights can still leave plain decoding at a near tie.
    /// </summary>
    [Theory]
    [MemberData(nameof(KQuantCases))]
    public void KQuantMatMul(string fmt, int k, int n)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, k);
        tg.B.Output("y", tg.B.MatMul(x, tg.RandW("w", DataType.Get(fmt), 0.1f, n, k)));
        Check(tg, x, k, againstPlain: true);
    }

    /// <summary>Shapes for <see cref="KQuantMatMulEightRows"/>: K-quant widths where CUDA's skinny GEMM takes plain 5-8-row steps.</summary>
    public static IEnumerable<object[]> KQuantEightRowCases()
    {
        foreach (var fmt in new[] { "q4_k", "q6_k" })
        {
            foreach (var (k, n) in new[] { (4096, 4096), (5120, 1024), (3072, 8192) })
            {
                yield return [fmt, k, n];
            }
        }
    }

    /// <summary>
    /// K-quant weights with 8 row-invariant rows: plain CUDA compiles give 5-8-row steps to the skinny GEMM (#209), row-invariant ones must
    /// keep those rows on the integer-dot matvec's single-row layout, so rows of 2-8-row steps still equal single-row steps.
    /// </summary>
    [Theory]
    [MemberData(nameof(KQuantEightRowCases))]
    public void KQuantMatMulEightRows(string fmt, int k, int n)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, k);
        tg.B.Output("y", tg.B.MatMul(x, tg.RandW("w", DataType.Get(fmt), 0.1f, n, k)));
        Check(tg, x, k, againstPlain: true, rows: 8);
    }

    /// <summary>
    /// Runs rows 1-<paramref name="rows"/> one per step, then the same rows in one step of 2 to <paramref name="rows"/> rows each, and compares
    /// bit for bit; <paramref name="againstPlain"/> also compares the single-row steps with those of a compile without row invariance
    /// (every vendor: plain and row-invariant SPIR-V compiles share the explicit <c>MQ_FMA_CHAIN</c> sum, #102 / #79).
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
        if (againstPlain)
        {
            var plain = Diff.RunVulkan(graph, steps[..rows], maxTokens: 16);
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
