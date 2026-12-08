using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The Q2_K/Q3_K, IQ1/IQ2/IQ3, TQ1_0/TQ2_0, MXFP4, NVFP4, FP8 and trellis weight formats on the GPU against the CPU oracle, whose
/// dequantizers match ggml bit for bit (Sharplight.Cpu.Tests.GgmlDequantTests; FP8: Sharplight.Cpu.Tests.Fp8DequantTests; trellis:
/// Sharplight.Cpu.Tests.TrellisDequantTests): matvec (decode), GEMM
/// (prefill), gather and MatMulId (MoE experts).
/// </summary>
public sealed class QuantFormatTests
{
    public static IEnumerable<object[]> Formats() =>
        new[] { "q2_k", "q3_k", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq1_s", "iq1_m", "tq1_0", "tq2_0", "mxfp4", "nvfp4", "f8e4m3", "f8e5m2", "f8e4m3_b32", "f8e4m3_b128",
                "trellis_v4k8_g128", "trellis_v4k6_g128", "trellis_v4k7_g128", "trellis_v2k5_g128", "trellis_v2k6_g128", "trellis_v2k7_g128",
                "nvfp4_gs", "q4z_g32", "q4z_g128", "q8z_g32", "q8z_g128", "nf4_b64", "fp4_b64", "q8a_g32", "q2s_g128", "q4_1_g64", "q8_1_g64", "q8_1b_g64", "q6_1_g64" }
            .Select(f => new object[] { f });

    [Theory, MemberData(nameof(Formats))]
    public void MatVec(string type) => MatMul(type, 1);

    [Theory, MemberData(nameof(Formats))]
    public void MatMulFewTokens(string type) => MatMul(type, 3);

    [Theory, MemberData(nameof(Formats))]
    public void Gemm(string type) => MatMul(type, 40);

    /// <summary>MXFP4 weights with large and tiny block scales: the f16 GEMM decode splits scales beyond half's range.</summary>
    [Theory]
    [InlineData(64f)]
    [InlineData(1f / 4096)]
    public void GemmMxfp4Scales(float scale) => MatMul("mxfp4", 40, scale);

    /// <summary>Block-scaled FP8 with scales whose product with 256 leaves half's normal range: the f16 GEMM decode multiplies in f32.</summary>
    [Theory]
    [InlineData("f8e4m3_b32", 1f / 65536)]
    [InlineData("f8e4m3_b128", 1f / 65536)]
    [InlineData("f8e4m3_b128", 4096f)]
    public void GemmFp8Scales(string type, float scale) => MatMul(type, 40, scale);

    private static void MatMul(string type, int tokens, float scale = 1f)
    {
        Gpu.Require();
        int K = 768;
        int N = 37;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var w = tg.RandW("w", DataType.Get(type), scale, N, K);
        tg.B.Output("y", tg.B.MatMul(x, w));
        bool tensorCores = tokens > 16;   // the prefill GEMM may round activations and weights to f16
        // Few rows may take the integer-dot matvec: activations exact under its 8-bit block quantization keep the bound tight.
        var xData = tensorCores ? Rnd.F((long)tokens * K, 3) : Rnd.ExactInt8((long)tokens * K, 3);
        // From 2 rows, formats without an integer-dot matvec take the skinny tensor-core GEMM (f16 weights and activations).
        bool reducedPrecision = tokens > 1;
        // Block-scaled FP8 weights take the fp8 GEMM (E4M3 activations, Fp8GemmTests) from 17 rows; without matrix_fp8 these
        // cases keep checking the f16 GEMM's decode of FP8 weights, the fallback path.
        IReadOnlySet<string>? disabled = tensorCores && type.StartsWith("f8e4m3_b", StringComparison.Ordinal)
            ? new HashSet<string> { Sharplight.Runtime.DeviceFeatures.MatrixFp8 } : null;
        Diff.Check("MatMul." + type, tg.B.Build(), new Step(tokens, 0, (x, xData)),
            atol: (reducedPrecision ? 5e-2 : 2e-3) * scale, rtol: reducedPrecision ? 1e-2 : 1e-3, disabledFeatures: disabled);
    }

    /// <summary>
    /// Single rows of the grid formats at K &gt;= 1024 (#1298): the split-K matvec (<c>matvec_sk</c>; on Apple10 Metal its sub-block steps,
    /// <c>MV_IQ_SUB</c>, the Q4_1_G64 run steps <c>MV_G64_SUB</c> of #2465, the Q4_K / Q5_K / Q6_K run steps <c>MV_KQ_SUB</c> of #2474 / #2476 and the Q4_0 half-block steps <c>MV_Q4_HALF</c>; #2478: their unpack forms), alone and as the dual gate / up pair with the SiLU·Mul epilogue, against the CPU oracle. K = 2304 is no multiple of
    /// the 256 sub-blocks a workgroup covers per iteration, N = 37 no multiple of the rows per workgroup.
    /// </summary>
    [Theory]
    [InlineData("iq2_xxs", false)]
    [InlineData("iq2_xs", false)]
    [InlineData("iq2_s", false)]
    [InlineData("iq3_xxs", false)]
    [InlineData("iq3_s", false)]
    [InlineData("iq2_xxs", true)]
    [InlineData("iq2_xs", true)]
    [InlineData("iq2_s", true)]
    [InlineData("iq3_xxs", true)]
    [InlineData("iq3_s", true)]
    [InlineData("q4_1_g64", false)]
    [InlineData("q4_1_g64", true)]
    [InlineData("q8_1_g64", false)]
    [InlineData("q8_1_g64", true)]
    [InlineData("q8_1b_g64", false)]
    [InlineData("q6_1_g64", false)]
    [InlineData("q6_1_g64", true)]
    [InlineData("q4_k", false)]
    [InlineData("q4_k", true)]
    [InlineData("q5_k", false)]
    [InlineData("q5_k", true)]
    [InlineData("q6_k", false)]
    [InlineData("q6_k", true)]
    [InlineData("q4_0", false)]
    [InlineData("q4_0", true)]
    public void SplitKMatVec(string type, bool dual)
    {
        Gpu.Require();
        const int K = 2304;
        const int N = 37;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var g = tg.B.MatMul(x, tg.RandW("wg", DataType.Get(type), 1f, N, K));
        tg.B.Output("y", dual ? tg.B.Mul(tg.B.Silu(g), tg.B.MatMul(x, tg.RandW("wu", DataType.Get(type), 1f, N, K))) : g);
        Diff.Check($"SplitKMatVec.{type}.{(dual ? "dual" : "single")}", tg.B.Build(), new Step(1, 0, (x, Rnd.ExactInt8(K, 3))), atol: 2e-3, rtol: 1e-3);
    }

    [Theory, MemberData(nameof(Formats))]
    public void Gather(string type)
    {
        Gpu.Require();
        int D = 512;
        int V = 11;
        var tg = new TG();
        var idx = tg.In("idx", DataType.I32, TG.T);
        var tbl = tg.RandW("tbl", DataType.Get(type), 1f, V, D);
        tg.B.Output("y", tg.B.Gather(tbl, idx));
        Diff.Check("Gather." + type, tg.B.Build(), new Step(5, 0, (idx, new[] { 3, 0, 10, 10, 7 })), atol: 1e-6, rtol: 1e-6);
    }

    [Theory, MemberData(nameof(Formats))]
    public void MatMulIdFewItems(string type) => MatMulId(type, 3);

    [Theory, MemberData(nameof(Formats))]
    public void MatMulIdGrouped(string type) => MatMulId(type, 70);

    private static void MatMulId(string type, int tokens)
    {
        Gpu.Require();
        int E = 8;
        int S = 4;
        int N = 96;
        int K = 512;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var ids = tg.In("ids", DataType.I32, TG.T, S);
        var w = tg.RandW("w", DataType.Get(type), 1f, E, N, K);
        tg.B.Output("y", tg.B.Emit1("MatMulId", [x, w, ids]));
        var rng = new Random(11 + tokens);
        int[] expertIds = [.. Enumerable.Range(0, tokens * S).Select(_ => rng.Next(E))];
        bool grouped = tokens * S > 16;
        var xData = grouped ? Rnd.F((long)tokens * K, 3) : Rnd.ExactInt8((long)tokens * K, 3);   // see MatMul
        // NVFP4 experts take the grouped FP4 GEMM where the device has block_scaled_fp4 (FP4 activations; Fp4GemmTests checks it). Their
        // random weights (one second-level scale per NVFP4_GS tensor) put the 8-bit activations of the grouped path up to 0.07 off.
        IReadOnlySet<string>? disabled = type.StartsWith("nvfp4", StringComparison.Ordinal) ? new HashSet<string> { DeviceFeatures.BlockScaledFp4 } : null;
        Diff.Check("MatMulId." + type, tg.B.Build(), new Step(tokens, 0, (x, xData), (ids, expertIds)),
            atol: grouped ? (disabled is null ? 5e-2 : 1e-1) : 2e-3, rtol: grouped ? 1e-2 : 1e-3, maxTokens: 128, disabledFeatures: disabled);
    }
}
