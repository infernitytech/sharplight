using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Metal;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

public sealed class MatMulTests
{
    public static IEnumerable<object[]> Cases()
    {
        foreach (var fmt in new[] { "f32", "f16", "bf16", "q8_0", "q4_0", "q4_k", "q5_k", "q6_k", "f8e4m3_b128", "f8e4m3_b32", "nvfp4" })
        {
            foreach (var t in new[] { 1, 2, 3, 8, 9, 16, 17, 20, 33, 40, 64 })
            {
                yield return [fmt, t];
            }
        }
    }

    // Batches of two or more rows may use reduced-precision (tensor core, f16 activation) products: the skinny GEMM for 2-64
    // rows, gemm_cm2 above. Allow ~1% there; single rows run on the f32 matvec and get tight bounds.
    private static double Atol(int t) => t > 1 ? 1.5e-1 : 2e-3;
    private static double Rtol(int t) => t > 1 ? 1e-2 : 1e-3;

    // Formats whose matvec may run on the integer-dot path. Its activations are quantized to 8 bits per 32-value block,
    // an absolute error proportional to the weight row's norm (large for these random weights: K-quant rows with
    // offsets up to ~10, Q6_K values up to ~50, NVFP4 rows of E2M1 values up to 6 times E4M3 scales), not to the output's
    // own size. IntDotExactActivations checks the arithmetic itself tightly.
    private static readonly HashSet<string> s_intDotFormats = ["q8_0", "q4_0", "q4_k", "q5_k", "q6_k", "nvfp4"];

    // Block-scaled E4M3 weights take the fp8 GEMM from 17 rows: activations quantized to E4M3 (4 significant bits), the
    // bound of Fp8GemmTests.RandomActivations.
    private static readonly HashSet<string> s_fp8GemmFormats = ["f8e4m3_b128", "f8e4m3_b32"];

    private static double Atol(string fmt, int t) => s_intDotFormats.Contains(fmt) ? 3.0 : s_fp8GemmFormats.Contains(fmt) && t > 16 ? 1.5 : Atol(t);
    private static double Rtol(string fmt, int t) => s_intDotFormats.Contains(fmt) ? Rtol(9) : s_fp8GemmFormats.Contains(fmt) && t > 16 ? 5e-2 : Rtol(t);

    [Theory]
    [MemberData(nameof(Cases))]
    public void WeightFormat(string fmt, int t)
    {
        Gpu.Require();
        int K = 512;
        int N = 96;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var w = tg.RandW("w", DataType.Get(fmt), 1f, N, K);
        tg.B.Output("y", tg.B.MatMul(x, w));
        // NVFP4 batches from 9 rows take the FP4 GEMM where the device has block_scaled_fp4, whose FP4 activations these bounds do not
        // allow (Fp4GemmTests checks it); here the weight decode of the other paths.
        IReadOnlySet<string>? disabled = fmt == "nvfp4" ? new HashSet<string> { DeviceFeatures.BlockScaledFp4 } : null;
        Diff.Check("MatMul." + fmt, tg.B.Build(), new Step(t, 0, (x, Rnd.F((long)t * K, 3))), atol: Atol(fmt, t), rtol: Rtol(fmt, t), what: $"T={t}",
            disabledFeatures: disabled);
    }

    /// <summary>
    /// Activations that 8-bit block quantization represents exactly (integers times a power of two, block maximum 127):
    /// the integer-dot matvec must then match the f32 reference as tightly as the f32 matvec.
    /// </summary>
    [Theory]
    [InlineData("q8_0", 1)]
    [InlineData("q8_0", 3)]
    [InlineData("q4_k", 1)]
    [InlineData("q4_k", 5)]
    [InlineData("q5_k", 2)]
    [InlineData("q5_k", 8)]
    [InlineData("q6_k", 1)]
    [InlineData("q6_k", 7)]
    [InlineData("q4_0", 1)]
    [InlineData("q4_0", 6)]
    [InlineData("q5_0", 1)]
    [InlineData("q5_0", 4)]
    [InlineData("iq4_nl", 2)]
    [InlineData("iq4_xs", 1)]
    [InlineData("iq4_xs", 3)]
    [InlineData("iq4_xs", 8)]
    [InlineData("mxfp4", 1)]
    [InlineData("mxfp4", 8)]
    [InlineData("nvfp4", 1)]
    [InlineData("nvfp4", 4)]
    [InlineData("nvfp4_gs", 1)]
    [InlineData("nvfp4_gs", 3)]
    [InlineData("q4z_g32", 1)]
    [InlineData("q4z_g32", 5)]
    [InlineData("q4z_g128", 1)]
    [InlineData("q4z_g128", 2)]
    [InlineData("q8z_g32", 1)]
    [InlineData("q8z_g128", 1)]
    [InlineData("q8z_g128", 6)]
    public void IntDotExactActivations(string fmt, int t)
    {
        Gpu.Require();
        int K = 1024;
        int N = 72;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var w = tg.RandW("w", DataType.Get(fmt), 1f, N, K);
        tg.B.Output("y", tg.B.MatMul(x, w));
        // NVFP4 rows take the FP4 GEMM at every row count where the device has block_scaled_fp4 (#1110), whose FP4 activations these
        // integers are not; here the integer-dot matvec of the other devices.
        IReadOnlySet<string>? disabled = fmt.StartsWith("nvfp4", StringComparison.Ordinal) ? new HashSet<string> { DeviceFeatures.BlockScaledFp4 } : null;
        Diff.Check("MatMul.exact8." + fmt, tg.B.Build(), new Step(t, 0, (x, Rnd.ExactInt8((long)t * K, 5))), atol: 2e-3, rtol: 1e-3, what: $"T={t}",
            disabledFeatures: disabled);
    }

    public static IEnumerable<object[]> FewRowCases()
        => from c in new (string Fmt, int N, int K, bool Dual)[]
            {
                ("q4_k", 200, 1024, false), ("q4_k", 200, 1024, true), ("q6_k", 2056, 2048, false), ("q5_k", 72, 512, false),
                ("q8_0", 136, 1024, true), ("q4_0", 8200, 256, false), ("f16", 96, 576, false), ("f32", 40, 64, true),
                ("q4_k", 72, 8192, true), ("iq4_xs", 2056, 2048, false), ("iq4_xs", 200, 1024, true), ("iq4_nl", 136, 1024, true),
                ("q8_0", 2056, 2048, false), ("q8_0", 136, 576, false), ("q8_0", 136, 544, false),
            }
           from t in new[] { 3, 4, 5, 8, 9, 12, 16 }
           select new object[] { c.Fmt, c.N, c.K, c.Dual, t };

    /// <summary>
    /// 3-16 rows with activations every path represents exactly (Metal: the few-row MMA kernel <c>matvec_mma</c>, #825, with two 8-row x tiles
    /// from 9 rows, #907; elsewhere the matvecs / skinny GEMMs): f32-tight against the CPU. 9-16 rows only on Metal: the other providers' GEMMs
    /// there (and Metal's from 17) read weights rounded to f16. Weight rows that fill no whole 8-row tile or workgroup (N = 200, 2056, 8200),
    /// pairs (gate / up with SiLU), K of one to a few 64-weight chunks per SIMD-group, and K = 8192 (8-16 chunks per SIMD-group: matvec_mma
    /// must not carry its MMA accumulator across chunks, #907). Q8_0 with K % 128 == 0 (K = 1024, 2048) runs on its repacked layout Q8_0R
    /// (<c>WeightRepack.Q8_0Split</c>), K = 576 too since #1449 (K % 64 == 0: 4-byte aligned codes; its per-block <c>matvec_mma</c> form
    /// <c>MM_BLK</c>, #1256). The stored-block Q8_0 form of <c>MM_BLK</c> runs only with <c>SHARPLIGHT_NO_REPACK=1</c> (K = 576 / 1024 / 2048
    /// here; #1793 checked it that way). K = 544 stays in the stored blocks, but <c>matvec_mma</c> needs K % 64 == 0, so on Metal its 9-16
    /// rows take the GEMM, which reads f16-rounded weights (<see cref="KQuantF16Weights"/>, #1793), and its 3-8 rows the f32 matvecs.
    /// </summary>
    [Theory]
    [MemberData(nameof(FewRowCases))]
    public void FewRowsExactActivations(string fmt, int n, int k, bool dual, int t)
    {
        Gpu.Require();
        if (t > 8 && Gpu.Device!.Info.Provider != MetalProvider.ProviderName)
        {
            Assert.Skip("9-16 rows are f32-exact on Metal's matvec_mma only.");
        }

        var tg = new TG();
        var x = tg.InF("x", TG.T, k);
        var y = tg.B.MatMul(x, tg.RandW("w", DataType.Get(fmt), 1f, n, k));
        if (dual)
        {
            y = tg.B.Mul(tg.B.Silu(y), tg.B.MatMul(x, tg.RandW("w2", DataType.Get(fmt), 1f, n, k)));
        }

        tg.B.Output("y", y);
        var g = tg.B.Build();
        var step = new Step(t, 0, (x, Rnd.ExactInt8((long)t * k, 11)));
        // The CPU oracle's own f32 error grows with the products' magnitude, not with the (possibly cancelled) output: from 8 rows its
        // f32 GEMM accumulates every output over all of K in its register tiles (#1157: q6_k [2048 -> 2056] at 8 rows, outputs of RMS 1.1e3, 8e-7 relative RMS
        // and up to 8.6e-3 from a float64 product; the CUDA int-dot matvec 7e-8 and 5e-4). So the absolute bound is at least 2e-5 of the
        // outputs' RMS; a lost MMA accumulator (#907, ~1e-3 relative) still misses it by 50x.
        if (KQuantF16Weights(fmt, n, k, t))
        {
            CheckF16WeightError($"MatMul.fewrows.{fmt}{(dual ? ".dual" : "")}", g, step, $"N={n} K={k} T={t}");
            return;
        }

        var reference = Diff.RunCpu(g, [step])[0];
        double rms = Math.Sqrt(reference.Sum(v => (double)v * v) / reference.Length);
        Diff.Check($"MatMul.fewrows.{fmt}{(dual ? ".dual" : "")}", g, step, atol: Math.Max(2e-3, 2e-5 * rms), rtol: 1e-3,
            what: $"N={n} K={k} T={t}");
    }

    /// <summary>
    /// A vocabulary-sized projection (160,000 outputs of K = 1,024, as Qwen3-0.6B's 151,936-token logits) at one decode row: its matvec
    /// runs 2 outputs per workgroup, 80,000 workgroups along X, which is above WebGPU's 65,535 per dimension, so the WebGPU provider folds
    /// the grid into Y (#2132; the q8_0 case, 174 MB). The f16 weight (327 MB) is above what one WebGPU binding addresses (2^28 bytes with
    /// more than 8 slots), so there it checks the split into row ranges (<c>LargestWeightBuffer</c>). The other providers dispatch it as it is.
    /// </summary>
    [Theory]
    [InlineData("q8_0", 1)]
    [InlineData("f16", 1)]
    public void OutputsBeyondTheWorkgroupLimit(string fmt, int t)
    {
        Gpu.Require();
        const int N = 160_000;
        const int K = 1024;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        tg.B.Output("y", tg.B.MatMul(x, tg.RandW("w", DataType.Get(fmt), 1f, N, K)));
        var g = tg.B.Build();
        var step = new Step(t, 0, (x, Rnd.ExactInt8((long)t * K, 17)));
        Diff.Check($"MatMul.wide.{fmt}", g, step, atol: 2e-3, rtol: 1e-3, what: $"N={N} K={K} T={t}");
    }

    public static IEnumerable<object[]> FewRowSiblingCases()
        => from fmt in new[] { "q4_k", "q6_k", "q8_0", "q4_0", "f16" } from t in new[] { 1, 3, 5, 8 } select new object[] { fmt, t };

    /// <summary>
    /// q / k / v projections of the same rows (widths 1,024 / 256 / 130: the last one ends in a partial 8-row tile) at decode row counts,
    /// against the CPU oracle with f32-exact activations: one row runs the multi-output split-K matvec, 3-8 rows on Metal each member's
    /// <c>matvec_mma</c> (#908 measured a multi-output form of it, benchmarks §344, and kept the members' launches).
    /// </summary>
    [Theory]
    [MemberData(nameof(FewRowSiblingCases))]
    public void FewRowSiblingProjections(string fmt, int t)
    {
        Gpu.Require();
        int k = 2048;
        var tg = new TG();
        var x = tg.InF("x", TG.T, k);
        foreach (var (name, n) in new[] { ("q", 1024L), ("k", 256L), ("v", 130L) })
        {
            tg.B.Output(name, tg.B.MatMul(x, tg.RandW("w" + name, DataType.Get(fmt), 1f, n, k)));
        }

        var g = tg.B.Build();
        var step = new Step(t, 0, (x, Rnd.ExactInt8((long)t * k, 13)));
        if (KQuantF16Weights(fmt, 1024, k, t))
        {
            CheckF16WeightError($"MatMul.fewrow-siblings.{fmt}", g, step, $"T={t}");
            return;
        }

        Diff.Check($"MatMul.fewrow-siblings.{fmt}", g, step, atol: 2e-3, rtol: 1e-3, what: $"T={t}");
    }

    /// <summary>
    /// True when <paramref name="t"/> rows of [<paramref name="n"/>, <paramref name="k"/>] weights of <paramref name="fmt"/> run a GEMM that
    /// multiplies the weights rounded to f16, so activations that are exact in f16 do not make its outputs f32-tight (#1178, #1161):
    /// CUDA's hand-written K-quant decode GEMM (<c>gemm_kq_native</c>) for Q4_K / Q5_K / Q6_K at 5-8 rows (#599; on Ada since #601,
    /// benchmarks §276.2), from 1,024 outputs (below that the int-dot matvec keeps 8 rows, <c>KQuantSkinnyFromFiveRows</c>) and whole
    /// 256-value blocks; and the skinny GEMM (<c>gemm_sk</c>, on NVIDIA its direct form) for Q8_0 at 5-8 rows from 1,024 outputs, where the
    /// Q8_0 int-dot matvec stops at 4 rows (<c>Q8DirectSkinnyIntDotMaxRows</c>) on CUDA and Vulkan: it decodes each weight to f16 (code × f16 block
    /// scale, rounded) before its MMA. Metal's 3-8 rows run <c>matvec_mma</c>, which stays f32-tight; its 9-16 rows run the two-tile
    /// <c>matvec_mma</c> only for K % 64 == 0 (<c>UseFewRowMma</c>) and the GEMM (f16 weights, as from 17 rows) otherwise (#1793: q8_0
    /// [544 -> 136] at 9-16 rows, |d| 6.4e-3 against an f32-exact bound of 2.8e-3).
    /// #1036: Q6_K [2048 -> 2056] at 5 and 8 rows on CUDA (RTX 4090, RTX 5090) failed the f32-exact bound before this split (5 rows up to
    /// |d| 0.34 of outputs of RMS ~1.1e3); its relative RMS error is 2.9e-4 at both row counts, the f16 rounding of the decoded weights
    /// (2^-11 / sqrt(3) = 2.8e-4 for uniformly distributed rounding), not activation rounding.
    /// </summary>
    private static bool KQuantF16Weights(string fmt, int n, int k, int t)
        => t is >= 5 and <= 8 && n >= 1024
           && (fmt is "q4_k" or "q5_k" or "q6_k" && TestSwitches.Provider == "cuda" && k % 256 == 0
               || fmt == "q8_0" && TestSwitches.Provider is "cuda" or "vulkan" && k % 64 == 0)
           || t is > 8 and <= 16 && k % 64 != 0 && TestSwitches.Provider == "metal";

    /// <summary>
    /// Bounds the relative RMS error against the CPU oracle of outputs computed with the weights rounded to f16 (<see cref="KQuantF16Weights"/>):
    /// about 2^-11 / sqrt(3) per weight, so the rounding alone stays below <see cref="F16WeightRelativeRms"/>.
    /// </summary>
    private static void CheckF16WeightError(string op, ComputeGraph g, Step step, string what)
    {
        var gpu = Diff.RunVulkan(g, [step])[0];
        var cpu = Diff.RunCpu(g, [step])[0];
        double err = 0, sum = 0;
        for (int i = 0; i < cpu.Length; i++)
        {
            Assert.True(float.IsFinite(gpu[i]), $"{op} {what}: output {i} is {gpu[i]}");
            err += ((double)gpu[i] - cpu[i]) * ((double)gpu[i] - cpu[i]);
            sum += (double)cpu[i] * cpu[i];
        }

        double rel = Math.Sqrt(err / sum);
        TestContext.Current.TestOutputHelper?.WriteLine($"{op} {what}: relative RMS {rel:E2} (f16 weights)");
        Assert.True(rel <= F16WeightRelativeRms, $"{op} {what}: relative RMS {rel:E2} > {F16WeightRelativeRms:E2}");
    }

    /// <summary>Relative RMS error bound of <see cref="CheckF16WeightError"/>.</summary>
    private const double F16WeightRelativeRms = 1e-3;

    public static IEnumerable<object[]> UnalignedRowCases()
        => from fmt in new[] { "q8_0", "q4_0", "q5_0", "iq4_nl", "mxfp4", "q4z_g32", "q8z_g32" } from k in new[] { 32, 96, 160 } from t in new[] { 1, 2, 3, 5, 8 } select new object[] { fmt, k, t };

    /// <summary>
    /// K % 64 == 32: the quantized activation rows (K + K / 4 bytes) of odd tokens start at 8-byte aligned addresses, so the integer-dot
    /// matvec must not declare its code loads 16-byte aligned there (#517). Every integer-dot block format whose blocks allow such K (those of 64
    /// and 128 values do not; MXFP4R is MoeTests.IntDotUnalignedRows).
    /// </summary>
    [Theory]
    [MemberData(nameof(UnalignedRowCases))]
    public void IntDotUnalignedRows(string fmt, int k, int t)
    {
        Gpu.Require();
        int n = 130;
        var tg = new TG();
        var x = tg.InF("x", TG.T, k);
        var w = tg.RandW("w", DataType.Get(fmt), 1f, n, k);
        tg.B.Output("y", tg.B.MatMul(x, w));
        Diff.Check("MatMul.unaligned8." + fmt, tg.B.Build(), new Step(t, 0, (x, Rnd.ExactInt8((long)t * k, 5))), atol: 2e-3, rtol: 1e-3, what: $"T={t} K={k}");
    }

    /// <summary>
    /// Prompt batches whose tiles of the CUDA provider's hand-written f16 GEMM (bf16 weights stored as f16) do not fill whole waves of
    /// the SMs run stream-K (the last waves' K steps shared evenly by every SM's block, the partial sums of a tile split between blocks
    /// added by the block holding its first K step), against the CPU oracle with activations that f16 represents exactly: 128 rows
    /// (64 x 256 tiles, each split across two or three blocks), 300 rows of 5,120 outputs (64 x 256 tiles, a partial last token tile) and 258 rows
    /// of 8,448 outputs (64 x 256 tiles, a full wave walked tile by tile first). Long K over few tiles runs on fewer blocks than SMs, about
    /// √(K / 64) per tile (#559): 138 rows of 3,072 → 768, 200 rows of 4,096 → 1,024 and 275 rows of 768 → 768 (128 x 128 tiles, 3-8
    /// blocks adding their partial sums per tile on the RTX PRO 6000).
    /// </summary>
    [Theory]
    [InlineData(128, 4096, 4096)]
    [InlineData(300, 5120, 2880)]
    [InlineData(258, 8448, 1024)]
    [InlineData(138, 768, 3072)]
    [InlineData(200, 1024, 4096)]
    [InlineData(275, 768, 768)]
    public void StreamKTiles(int t, int n, int k)
    {
        Gpu.Require();
        var tg = new TG();
        var x = tg.InF("x", TG.T, k);
        var w = tg.RandW("w", DataType.BF16, 1f, n, k);
        tg.B.Output("y", tg.B.MatMul(x, w));
        Diff.Check("MatMul.streamk", tg.B.Build(), new Step(t, 0, (x, Rnd.ExactInt8((long)t * k, 11))), atol: 2e-3, rtol: 1e-3, maxTokens: t,
            what: $"T={t} N={n} K={k}");
    }

    /// <summary>
    /// A batch whose shared tiles fill at least a wave (300 rows of 256 outputs per fifth of the SMs plus 768: 64 x 256 tiles, 95 on the
    /// RTX PRO 4500's 82 SMs, 200 on the RTX PRO 6000's 188; the lowering's estimate takes stream-K on them for 46-200 SMs) runs the
    /// CUDA provider's f16 GEMM stream-K with each cut tile continued from the previous block's accumulators: its outputs equal bit for
    /// bit those of the same rows in a batch of 2,100 rows, which walks tile by tile (every tile configuration sums K in the same order).
    /// With fewer shared tiles than blocks (a fixed 5,120 outputs on the RTX PRO 6000, #81) the kernel adds the blocks' partial sums
    /// instead, a different rounding.
    /// </summary>
    [Fact]
    public void StreamKMatchesTileWalkBitwise()
    {
        Gpu.RequireCuda();
        int n = 256 * (Gpu.ComputeUnits > 0 ? Gpu.ComputeUnits / 5 + 3 : 20);
        var (part, whole) = RunPrefix("bf16", 300, 2100, n, 2880);
        Assert.Equal(whole, part);
    }

    /// <summary>
    /// The outputs of the first <paramref name="rows"/> rows of a [<paramref name="n"/>, <paramref name="k"/>] matmul of <paramref name="fmt"/>
    /// weights run as a batch of <paramref name="rows"/> and as one of <paramref name="wholeRows"/> rows (bit patterns).
    /// </summary>
    private static (int[] Part, int[] Whole) RunPrefix(string fmt, int rows, int wholeRows, int n, int k)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, k);
        tg.B.Output("y", tg.B.MatMul(x, tg.RandW("w", DataType.Get(fmt), 0.05f, n, k)));
        using var m = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = Gpu.Device! }],
            Compile = new CompileOptions { MaxTokens = wholeRows },
            DeviceReserveBytes = 0,
        });
        var input = Rnd.F((long)wholeRows * k, 21);
        int[] Run(int t)
        {
            m.SetInput(x, MemoryMarshal.AsBytes(input.AsSpan(0, t * k)));
            var p = new RunParameters();
            p.Symbols["T"] = t;
            m.Run(p);
            var y = new float[(long)t * n];
            m.GetOutput<float>("y", y);
            return [.. y.Take(rows * n).Select(BitConverter.SingleToInt32Bits)];
        }

        return (Run(rows), Run(wholeRows));
    }

    [Theory]
    [InlineData("f32", 288, 100)]
    [InlineData("f16", 160, 33)]
    [InlineData("q8_0", 96, 130)]
    [InlineData("q4_0", 64, 7)]
    [InlineData("bf16", 40, 17)]
    [InlineData("f32", 16, 8)]
    [InlineData("f16", 64, 8)]
    [InlineData("f32", 24, 40)]
    public void OddShapes(string fmt, int K, int N)
    {
        Gpu.Require();
        foreach (var t in new[] { 1, 5, 17 })
        {
            var tg = new TG();
            var x = tg.InF("x", TG.T, K);
            var w = tg.RandW("w", DataType.Get(fmt), 1f, N, K);
            tg.B.Output("y", tg.B.MatMul(x, w));
            Diff.Check("MatMul.odd." + fmt, tg.B.Build(), new Step(t, 0, (x, Rnd.F((long)t * K, 3))), atol: Atol(fmt, t), rtol: Rtol(fmt, t), what: $"T={t} K={K} N={N}");
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(12)]
    public void StridedAndHigherRankInputs(int t)
    {
        Gpu.Require();
        var tg = new TG();
        var x = tg.InF("x", TG.T, 8, 72);
        var xs = tg.B.Slice(x, 2, 8, 64);                      // [T,8,64] strided view, rows are not dense
        var w = tg.RandW("w", DataType.F32, 0.5f, 40, 64);
        tg.B.Output("y", tg.B.MatMul(xs, w));
        var xp = tg.B.Permute(x, 0, 2, 1);                     // [T,72,8]: inner axis not contiguous -> dense temp
        var w2 = tg.RandW("w2", DataType.F16, 0.5f, 24, 8);
        tg.B.Output("y2", tg.B.MatMul(xp, w2));
        Diff.Check("MatMul.strided", tg.B.Build(), new Step(t, 0, (x, Rnd.F((long)t * 576, 3))), atol: Atol(t * 8), rtol: Rtol(t * 8), what: $"T={t}");
    }

    /// <summary>
    /// Several matmuls reading the same rows (Q/K/V-like) share one f16 copy of the activations for the skinny GEMM and gemm_cm2;
    /// each result must still match its own reference, across the int-dot, skinny and GEMM row ranges.
    /// </summary>
    [Theory]
    [InlineData("f8e4m3_b128")]
    [InlineData("f16")]
    [InlineData("q8_0")]
    public void SharedActivationRows(string fmt)
    {
        Gpu.Require();
        foreach (var t in new[] { 1, 3, 12, 40 })
        {
            int K = 512;
            var tg = new TG();
            var x = tg.InF("x", TG.T, K);
            var xn = tg.B.Mul(x, x);
            tg.B.Output("q", tg.B.MatMul(xn, tg.RandW("wq", DataType.Get(fmt), 1f, 128, K)));
            tg.B.Output("k", tg.B.MatMul(xn, tg.RandW("wk", DataType.Get(fmt), 1f, 64, K)));
            tg.B.Output("v", tg.B.MatMul(xn, tg.RandW("wv", DataType.Get(fmt), 1f, 96, K)));
            Diff.Check("MatMul.shared." + fmt, tg.B.Build(), new Step(t, 0, (x, Rnd.F((long)t * K, 3))), atol: Atol(fmt, t), rtol: Rtol(fmt, t), what: $"T={t}");
        }
    }

    /// <summary>
    /// Large row counts with a K long enough for the split-K tensor-core GEMM (f32 weights under reduced precision, as in the
    /// fc2 projection of transformer encoders): 1500 rows end in a partial 128-row tile. A static [1, T, K] input flattens to
    /// T rows per leading row: the split-K launches must take their row count from the input, not from its f16 copy.
    /// </summary>
    [Theory]
    [InlineData("f32", 1500, 1536, 384, true, false)]
    [InlineData("f32", 1500, 1536, 384, true, true)]
    [InlineData("f16", 1500, 1536, 384, false, true)]
    [InlineData("f32", 1500, 1536, 384, false, true)]
    public void LargeRowsSplitK(string fmt, int t, int K, int N, bool reduced, bool staticRows)
    {
        Gpu.Require();
        var tg = new TG();
        var x = staticRows ? tg.InF("x", 1, t, K) : tg.InF("x", TG.T, K);
        var w = tg.RandW("w", DataType.Get(fmt), 1f, N, K);
        tg.B.Output("y", tg.B.MatMul(x, w));
        Diff.Check("MatMul.splitk." + fmt, tg.B.Build(), new Step(t, 0, (x, Rnd.F((long)t * K, 3))), atol: 0.5, rtol: 1e-2,
            maxTokens: t, what: $"T={t} K={K} N={N} reduced={reduced} static={staticRows}", allowReducedPrecision: reduced);
    }
}
