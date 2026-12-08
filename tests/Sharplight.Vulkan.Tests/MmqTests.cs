using Sharplight.Runtime;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The int8 tensor-core GEMMs (<c>mmq.slang</c> from 33 rows, needs <c>matrix_int8</c>; on CUDA with <c>native_gemm_int8</c> the
/// hand-written <c>gemm_mmq_native.cu</c> from 65 rows, Q8_0 from 33 where it is preferred, from 17 for K >= 4096, #1689) against the CPU oracle,
/// and the f16 tensor-core GEMM that replaces it when the feature is disabled. Every supported weight format is switched to
/// the int8 GEMM for these tests (by default only some formats use it).
/// </summary>
public sealed class MmqTests
{
    /// <summary>
    /// Devices without int8 matrices run these batches on a GEMM with f16 operands, which the exact-activation tolerances do not
    /// allow; only the 8x8 form (Metal) is turned off, so devices with int8 matrices still run the int8 GEMM under test.
    /// </summary>
    private static readonly HashSet<string> s_noHalfOperands = [DeviceFeatures.MatrixF16Small];

    private static readonly string[] s_formats = ["q8_0", "q4_k", "q5_k", "q6_k", "iq4_nl", "iq4_xs", "q4z_g32", "q4z_g128"];

    public static IEnumerable<object[]> Cases()
    {
        foreach (var fmt in s_formats)
        {
            foreach (var (t, n) in new[] { (65, 96), (150, 100), (192, 520), (200, 100), (300, 520), (200, 97), (300, 3001) })
            {
                yield return [fmt, t, n];
            }
        }
    }

    public static IEnumerable<object[]> Formats() => s_formats.Select(f => new object[] { f });

    /// <summary>Every supported weight format on the int8 GEMM at every size.</summary>
    private static readonly MatMulKernelOptions s_everyFormat = new()
    {
        Int8GemmFormats = GraphLowerer.MmqSupportedFormats,
        Int8GemmLargeOnlyFormats = new HashSet<DataType>(),
    };

    private static void Run(string fmt, int t, int n, int k, float[] x, double atol, double rtol, IReadOnlySet<string>? disabled = null)
    {
        Gpu.Require();
        var tg = new TG();
        var xv = tg.InF("x", TG.T, k);
        var w = tg.RandW("w", DataType.Get(fmt), 1f, n, k);
        tg.B.Output("y", tg.B.MatMul(xv, w));
        Diff.Check("MatMul.mmq." + fmt, tg.B.Build(), new Step(t, 0, (xv, x)), atol: atol, rtol: rtol, maxTokens: Math.Max(t, 64),
            what: $"T={t} N={n} K={k}", disabledFeatures: disabled, matMulKernels: s_everyFormat);
    }

    /// <summary>
    /// A row norm read by Q8_0 matmuls writes the q8_1 rows of their int-dot matvecs for decode steps; at prefill sizes the int8
    /// GEMM readers (from 33 rows) must quantize into those rows themselves. #78: when no reader's int-dot range extended the copy
    /// past 8 rows, nothing did, and the GEMMs read unwritten rows (Qwen3.8-27B Q8_0: NaN logits from 171-token prompts).
    /// </summary>
    [Theory]
    [InlineData(4)]
    [InlineData(40)]
    [InlineData(200)]
    public void NormThenGemms(int t)
    {
        Gpu.Require();
        const int K = 1024;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var n = tg.B.RmsNorm(x, tg.RandW("nw", DataType.F32, 1f, K), 1e-6f);
        var g = tg.B.MatMul(n, tg.RandW("wg", DataType.Q8_0, 0.05f, 1024, K));
        var u = tg.B.MatMul(n, tg.RandW("wu", DataType.Q8_0, 0.05f, 1024, K));
        tg.B.Output("h", tg.B.Mul(tg.B.Silu(g), u));
        Diff.Check("NormThenMmq", tg.B.Build(), new Step(t, 0, (x, Rnd.F((long)t * K, 3))), atol: 2e-2, rtol: 2e-2, maxTokens: 256,
            what: $"T={t}", matMulKernels: s_everyFormat);
    }

    /// <summary>
    /// Random activations: 8-bit block quantization errs in proportion to the weight row's norm (large for these random
    /// weights), as for the integer-dot matvec in <see cref="MatMulTests"/>.
    /// </summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void RandomActivations(string fmt, int t, int n)
    {
        const int K = 512;
        Run(fmt, t, n, K, Rnd.F((long)t * K, 3), atol: 3.0, rtol: 1e-2);
    }

    /// <summary>Activations that q8_1 represents exactly: the int8 GEMM must then match the f32 reference closely.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void ExactActivations(string fmt, int t, int n)
    {
        const int K = 1024;
        Run(fmt, t, n, K, Rnd.ExactInt8((long)t * K, 5), atol: 2e-3, rtol: 1e-3, disabled: s_noHalfOperands);
    }

    /// <summary>A grid large enough to run without split-K (and the 128-token tile with partial row and column tiles).</summary>
    [Theory]
    [MemberData(nameof(Formats))]
    public void LargeGrid(string fmt)
    {
        const int K = 256;
        const int T = 1000;
        Run(fmt, T, 3000, K, Rnd.ExactInt8((long)T * K, 7), atol: 2e-3, rtol: 1e-3, disabled: s_noHalfOperands);
    }

    /// <summary>
    /// A grid of one weight tile with a long K: the hand-written int8 MMA GEMM (CUDA, <c>native_gemm_int8</c>) splits K four ways and
    /// reduces in the last block of the tile; other GEMMs take their own splits.
    /// </summary>
    [Theory]
    [MemberData(nameof(Formats))]
    public void SplitK(string fmt)
    {
        const int K = 2048;
        const int T = 100;
        Run(fmt, T, 96, K, Rnd.ExactInt8((long)T * K, 11), atol: 4e-3, rtol: 1e-3, disabled: s_noHalfOperands);
    }

    /// <summary>
    /// Split-K with an odd output width: the partial slices' rows (stride N) and the output rows are not 8-byte aligned on odd
    /// tokens, and the last column's sum must land in its own column (#182 review: misaligned float2 stores / loads).
    /// </summary>
    [Theory]
    [MemberData(nameof(Formats))]
    public void SplitKOddWidth(string fmt)
    {
        const int K = 2048;
        const int T = 100;
        Run(fmt, T, 97, K, Rnd.ExactInt8((long)T * K, 13), atol: 4e-3, rtol: 1e-3, disabled: s_noHalfOperands);
    }

    /// <summary>The 128-token tile with partial row and column tiles at an odd output width (a vocabulary such as 32001).</summary>
    [Theory]
    [MemberData(nameof(Formats))]
    public void LargeGridOddWidth(string fmt)
    {
        const int K = 256;
        const int T = 1000;
        Run(fmt, T, 3001, K, Rnd.ExactInt8((long)T * K, 17), atol: 2e-3, rtol: 1e-3, disabled: s_noHalfOperands);
    }

    /// <summary>
    /// Q8_0 rows that are not multiples of 16 bytes (#1449): K % 128 == 64 repacks them to Q8_0R with 4-byte aligned codes (K = 1344:
    /// 10.5 steps of the hand-written GEMM, whose last step holds 64 values) and K % 256 == 128 with 8-byte aligned ones (K = 1408), as
    /// gpt-oss's LM head [2880 → 201088]. The 64-row token tile (40 / 64 rows), the 128-row tile with a partial column tile (150 rows, 520
    /// outputs) and a narrow grid that splits K (100 rows, 96 outputs: the tail in the last split only).
    /// </summary>
    [Theory]
    [InlineData(1344, 40, 520)]
    [InlineData(1344, 64, 520)]
    [InlineData(1344, 150, 520)]
    [InlineData(1344, 100, 96)]
    [InlineData(1408, 64, 520)]
    [InlineData(1408, 100, 97)]
    public void Q8UnalignedRows(int k, int t, int n)
        => Run("q8_0", t, n, k, Rnd.ExactInt8((long)t * k, 19), atol: 4e-3, rtol: 1e-3, disabled: s_noHalfOperands);

    /// <summary>With <c>matrix_int8</c> disabled the same batches run on the f16 tensor-core GEMM.</summary>
    [Theory]
    [MemberData(nameof(Formats))]
    public void Int8MatrixDisabled(string fmt)
    {
        const int K = 512;
        const int T = 130;
        Run(fmt, T, 96, K, Rnd.F((long)T * K, 3), atol: 0.25, rtol: 1e-2, disabled: new HashSet<string> { DeviceFeatures.MatrixInt8 });
    }
}
