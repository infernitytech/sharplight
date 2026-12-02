using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The K-quant decode GEMM at decode batches of 9-64 rows (on CUDA C++ except Ada from 5 rows, #599) against the CPU: on Vulkan devices with the MMA fragment layout the
/// cooperative-matrix kernel (<c>gemm_kq.slang</c>), on CUDA the hand-written one (<c>gemm_kq_native.cu</c>), elsewhere the generated
/// GEMMs. Single projections with bias rows (a partial last weight tile; K = 1280: five superblocks, Q6_K rows of 1050 bytes whose
/// blocks start at any even byte), the q / k / v multi-output form, and the dual gate / up form with its activation in the store.
/// At 5-8 rows Vulkan and CUDA on Ada run the int-dot matvec (<c>mmvq.slang</c>) by design, whose 8-bit activations these bounds do not
/// allow: those cases take exactly representable ones (<see cref="Activations"/>) under the same bounds, and random ones
/// under a relative RMS bound (#620).
/// </summary>
public sealed class KQuantDecodeGemmTests
{
    private static DataType Format(string format) => format switch { "q4_k" => DataType.Q4_K, "q5_k" => DataType.Q5_K, _ => DataType.Q6_K };

    /// <summary>Largest row count that any provider gives the int-dot matvec for K-quants.</summary>
    private const int IntDotRows = 8;

    /// <summary>
    /// Random activations, up to <see cref="IntDotRows"/> rows ones that both the int-dot matvec's q8_1 blocks and f16 represent exactly
    /// (scaled to about <see cref="Rnd.F"/>'s magnitude: the f16 GEMMs' errors, and so the absolute bounds, grow with it).
    /// </summary>
    private static float[] Activations(int rows, int k, int seed)
        => rows <= IntDotRows ? Array.ConvertAll(Rnd.ExactInt8((long)rows * k, seed), v => v * 0.25f) : Rnd.F((long)rows * k, seed);

    /// <summary>
    /// Random activations up to <see cref="IntDotRows"/> rows: the error of the int-dot matvec's 8-bit activations is proportional to the
    /// weight rows' norms, not to each output, so only the relative RMS error over all outputs is bounded (0.3-0.5 % of a product and 0.6 % of
    /// a gated pair on the matvec, 0.03-0.05 % on the f16 GEMMs).
    /// </summary>
    private static void CheckRandomRms(ComputeGraph graph, Value x, int rows, int k, int seed, double bound)
    {
        if (rows > IntDotRows)
        {
            return;
        }

        Step[] steps = [new Step(rows, 0, (x, Rnd.F((long)rows * k, seed)))];
        var actual = Diff.RunVulkan(graph, steps)[0];
        var expected = Diff.RunCpu(graph, steps)[0];
        double error = 0, norm = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = (double)actual[i] - expected[i];
            error += d * d;
            norm += (double)expected[i] * expected[i];
        }

        double rms = Math.Sqrt(error / norm);
        TestContext.Current.TestOutputHelper?.WriteLine($"T={rows}: relative RMS error {rms:E2}");
        Assert.True(rms <= bound, $"T={rows}: relative RMS error {rms:E2} of random activations (bound {bound:E1})");
    }

    [Theory]
    [InlineData("q4_k", 9)]
    [InlineData("q4_k", 16)]
    [InlineData("q4_k", 32)]
    [InlineData("q4_k", 47)]
    [InlineData("q4_k", 64)]
    [InlineData("q5_k", 17)]
    [InlineData("q5_k", 40)]
    [InlineData("q5_k", 64)]
    [InlineData("q6_k", 12)]
    [InlineData("q6_k", 33)]
    [InlineData("q6_k", 64)]
    public void ProjectionWithBias(string format, int rows)
    {
        Gpu.Require();
        const int K = 1280, N = 336;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var y = tg.B.MatMul(x, tg.RandW("w", Format(format), 0.05f, N, K));
        tg.B.Output("y", tg.B.Add(y, tg.RandW("b", DataType.F32, 0.5f, N)));
        Diff.Check("KQuantDecode." + format, tg.B.Build(), new Step(rows, 0, (x, Rnd.F((long)rows * K, 3))), atol: 2e-2, rtol: 1e-2, what: $"T={rows}");
    }

    /// <summary>Wide matrices, whose grids of many 64-row weight tiles split K between workgroups or not depending on the batch.</summary>
    [Theory]
    [InlineData("q4_k", 24, 4096, 4096)]
    [InlineData("q4_k", 64, 12288, 1024)]
    [InlineData("q6_k", 48, 1024, 3072)]
    [InlineData("q6_k", 20, 4096, 1536)]
    // 5-8 rows: on CUDA (not Ada) past the int-dot matvec's 4 rows on the hand-written K-quant GEMM instead of the skinny GEMM (#599);
    // on Vulkan and Ada on the int-dot matvec (#620).
    [InlineData("q4_k", 5, 4096, 4096)]
    [InlineData("q4_k", 8, 12288, 1024)]
    [InlineData("q5_k", 6, 2048, 1536)]
    [InlineData("q6_k", 7, 4096, 1536)]
    // An odd width: every other output row (and partial-sum row of a K split) starts at an odd float, so the stores cannot always be
    // float2 (misaligned address on CUDA, #1032).
    [InlineData("q4_k", 9, 1101, 5120)]
    [InlineData("q4_k", 7, 1101, 5120)]
    [InlineData("q5_k", 33, 1101, 5120)]
    [InlineData("q6_k", 5, 1101, 5120)]
    [InlineData("q6_k", 64, 1101, 5120)]
    public void WideProjection(string format, int rows, int n, int k)
    {
        Gpu.Require();
        var tg = new TG();
        var x = tg.InF("x", TG.T, k);
        tg.B.Output("y", tg.B.MatMul(x, tg.RandW("w", Format(format), 0.05f, n, k)));
        var graph = tg.B.Build();
        Diff.Check("KQuantDecode.wide." + format, graph, new Step(rows, 0, (x, Activations(rows, k, 5))), atol: 3e-2, rtol: 1e-2,
            what: $"[{k}→{n}] T={rows}");
        CheckRandomRms(graph, x, rows, k, 5, 7e-3);
    }

    [Theory]
    [InlineData("q4_k", 40)]
    [InlineData("q5_k", 64)]
    [InlineData("q6_k", 20)]
    public void QkvProjections(string format, int rows)
    {
        Gpu.Require();
        const int K = 1280;
        int[] widths = [256, 128, 80];
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        for (int o = 0; o < widths.Length; o++)
        {
            var y = tg.B.MatMul(x, tg.RandW("w" + o, Format(format), 0.05f, widths[o], K));
            tg.B.Output("y" + o, tg.B.Add(y, tg.RandW("b" + o, DataType.F32, 0.5f, widths[o])));
        }

        Diff.Check("KQuantDecode.qkv." + format, tg.B.Build(), new Step(rows, 0, (x, Rnd.F((long)rows * K, 7))), atol: 2e-2, rtol: 1e-2, what: $"T={rows}");
    }

    /// <summary>
    /// q / k / v projections with bias rows wide enough for the skinny GEMM's 5-8 rows, which CUDA (not Ada) gives each member's hand-written
    /// K-quant GEMM (#599; the bias as its own launch), and the multi-output form from 9 rows.
    /// </summary>
    [Theory]
    [InlineData("q4_k", 5)]
    [InlineData("q4_k", 8)]
    [InlineData("q6_k", 6)]
    [InlineData("q5_k", 12)]
    public void WideQkvProjections(string format, int rows)
    {
        Gpu.Require();
        const int K = 1280;
        int[] widths = [2048, 1024, 1024];
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        for (int o = 0; o < widths.Length; o++)
        {
            var y = tg.B.MatMul(x, tg.RandW("w" + o, Format(format), 0.05f, widths[o], K));
            tg.B.Output("y" + o, tg.B.Add(y, tg.RandW("b" + o, DataType.F32, 0.5f, widths[o])));
        }

        var graph = tg.B.Build();
        Diff.Check("KQuantDecode.qkv-wide." + format, graph, new Step(rows, 0, (x, Activations(rows, K, 13))), atol: 3e-2, rtol: 1e-2,
            what: $"T={rows}");
        CheckRandomRms(graph, x, rows, K, 13, 7e-3);
    }

    /// <summary>silu(x · Wgᵀ) · (x · Wuᵀ) (or gelu_tanh); 1000 outputs end in a partial 32-output tile of the dual form.</summary>
    [Theory]
    [InlineData("q4_k", 9, false, 4096)]
    [InlineData("q4_k", 16, false, 4096)]
    [InlineData("q4_k", 40, false, 4096)]
    [InlineData("q4_k", 64, false, 4096)]
    [InlineData("q6_k", 20, true, 1000)]
    [InlineData("q6_k", 48, false, 4096)]
    [InlineData("q4_k", 20, true, 1000)]
    [InlineData("q5_k", 64, true, 1000)]
    [InlineData("q4_k", 5, false, 4096)]
    [InlineData("q4_k", 8, false, 4096)]
    [InlineData("q5_k", 6, true, 4096)]
    [InlineData("q6_k", 7, false, 4096)]
    public void GatedProjection(string format, int rows, bool gelu, int n)
    {
        Gpu.Require();
        const int K = 512;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var gate = tg.B.MatMul(x, tg.RandW("wg", Format(format), 0.05f, n, K));
        var y = tg.B.Mul(gelu ? tg.B.Unary("GeluTanh", gate) : tg.B.Silu(gate), tg.B.MatMul(x, tg.RandW("wu", Format(format), 0.05f, n, K)));
        tg.B.Output("y", y);
        // silu(g) · u multiplies the errors of both products (f16 dequantized weights and activations), which are proportional to the
        // weight rows' norms rather than to each output: the bound is relative to the largest output, as on CUDA.
        var graph = tg.B.Build();
        Step[] steps = [new Step(rows, 0, (x, Activations(rows, K, 11)))];
        var actual = Diff.RunVulkan(graph, steps)[0];
        var expected = Diff.RunCpu(graph, steps)[0];
        double scale = expected.Max(MathF.Abs);
        Assert.True(scale > 0);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 3e-3 * scale, $"T={rows} N={n} y[{i}]: {actual[i]} vs {expected[i]} (scale {scale})");
        }

        CheckRandomRms(graph, x, rows, K, 11, 1e-2);
    }

    /// <summary>
    /// The same projection with the K-quant decode GEMMs and with the generated gemm_cm2 (<see cref="DeviceFeatures.MatrixMmaLayout"/>
    /// and <see cref="DeviceFeatures.NativeGemmKQuant"/> disabled) agree closely: both dequantize the weights to f16 and read the f16
    /// copy of x.
    /// </summary>
    [Theory]
    [InlineData("q4_k", 32, false)]
    [InlineData("q6_k", 64, false)]
    [InlineData("q6_k", 20, true)]
    [InlineData("q5_k", 48, true)]
    public void MatchesTheGeneratedGemm(string format, int rows, bool gated)
    {
        Gpu.Require();
        const int K = 1280, N = 336;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var y = tg.B.MatMul(x, tg.RandW("w", Format(format), 0.05f, N, K));
        if (gated)
        {
            y = tg.B.Mul(tg.B.Silu(y), tg.B.MatMul(x, tg.RandW("u", Format(format), 0.05f, N, K)));
        }

        tg.B.Output("y", y);
        var graph = tg.B.Build();
        Step[] steps = [new Step(rows, 0, (x, Rnd.F((long)rows * K, 13)))];
        var actual = Diff.RunVulkan(graph, steps)[0];
        var reference = Diff.RunVulkan(graph, steps, disabledFeatures: new HashSet<string> { DeviceFeatures.MatrixMmaLayout, DeviceFeatures.NativeGemmKQuant })[0];
        double scale = reference.Max(MathF.Abs);
        for (int i = 0; i < reference.Length; i++)
        {
            Assert.True(Math.Abs(reference[i] - actual[i]) <= 1e-3 * scale, $"y[{i}]: {actual[i]} vs the generated GEMM's {reference[i]}");
        }
    }
}
