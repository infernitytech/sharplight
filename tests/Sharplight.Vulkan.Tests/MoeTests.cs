using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>MatMulId (expert-indexed matmul): per-item matvec for few rows, grouped-by-expert GEMM for many.</summary>
public sealed class MoeTests
{
    // Grouped (tensor-core / tiled) path above 16 (token, slot) items may round activations/weights to f16 (K-quant
    // weights in two steps: the block scale, then the scaled code).
    private static double Atol(int items) => items > 16 ? 2.5e-1 : 2e-3;
    private static double Rtol(int items) => items > 16 ? 1e-2 : 1e-3;

    // Up to 128 items, q8_0 and K-quant experts with K % 256 == 0 may run on the integer-dot matvec, which quantizes the
    // activations to 8 bits per 32-value block: an absolute error proportional to the (large) norms of these random
    // weight rows. IntDotExactActivations checks its arithmetic tightly.
    private static bool IntDot(string fmt, int items, int k)
        => items <= 128 && (k % 256 == 0 && fmt is "q4_k" or "q5_k" or "q6_k" or "iq4_xs" || k % 32 == 0 && fmt is "q8_0" or "q4_0" or "q5_0" or "iq4_nl" or "mxfp4");

    // Above the matvec, K-quant experts may run on CUDA's expert-grouped int8 MMA GEMM (GeForce Ada since #1580, GeForce Blackwell
    // since #1684, elsewhere with SHARPLIGHT_NATIVE_MOE_INT8=1), which quantizes the activations to q8_1 rows: the same error as the
    // integer-dot matvec. Int8GemmExactActivations checks its arithmetic tightly (#1874).
    private static bool Int8Gemm(string fmt, int k)
        => k % 256 == 0 && fmt is "q4_k" or "q5_k" or "q6_k" && Gpu.Device?.Info.Features is { } f && f.Contains(DeviceFeatures.NativeGemmInt8)
           && (Sharplight.Shaders.DiagnosticSwitches.NativeMoeInt8
               ?? (f.Contains(DeviceFeatures.NativeGemmInt8Preferred) || f.Contains(DeviceFeatures.HalfRateF32Accumulation)));

    private static double Atol(string fmt, int items, int k) => IntDot(fmt, items, k) || Int8Gemm(fmt, k) ? 3.0 : Atol(items);

    private static double Rtol(string fmt, int items, int k) => IntDot(fmt, items, k) || Int8Gemm(fmt, k) ? 1e-2 : Rtol(items);

    /// <summary>ids pattern: "random" (all experts), "few" (only experts 1 and 5 get tokens), "one" (a single expert).</summary>
    private static int[] Ids(string pattern, int t, int s, int e)
    {
        var rng = new Random(11 + t * 31 + s);
        return pattern switch
        {
            "few" => [.. Enumerable.Range(0, t * s).Select(_ => rng.Next(2) == 0 ? 1 : 5)],
            "one" => [.. Enumerable.Range(0, t * s).Select(_ => e - 1)],
            _ => [.. Enumerable.Range(0, t * s).Select(_ => rng.Next(e))],
        };
    }

    private static void Run(string fmt, int t, int s, bool perSlot, string pattern, int E = 8, int N = 96, int K = 512, bool exactInt8 = false)
    {
        Gpu.Require();
        var tg = new TG();
        var x = perSlot ? tg.InF("x", TG.T, s, K) : tg.InF("x", TG.T, K);
        var ids = tg.In("ids", DataType.I32, TG.T, s);
        var w = tg.RandW("w", DataType.Get(fmt), 1f, E, N, K);
        tg.B.Output("y", tg.B.Emit1("MatMulId", [x, w, ids]));
        int items = t * s;
        long xElements = (long)(perSlot ? items : t) * K;
        var xData = exactInt8 ? Rnd.ExactInt8(xElements, 3) : Rnd.F(xElements, 3);
        double atol = exactInt8 ? Atol(items) : Atol(fmt, items, K);
        double rtol = exactInt8 ? Rtol(items) : Rtol(fmt, items, K);
        Diff.Check("MatMulId." + fmt, tg.B.Build(), new Step(t, 0, (x, xData), (ids, Ids(pattern, t, s, E))),
            atol: atol, rtol: rtol, maxTokens: 128, what: $"T={t} S={s} perSlot={perSlot} ids={pattern}");
    }

    /// <summary>Activations exactly representable in 8 bits per block: the integer-dot expert matvec must match tightly.</summary>
    [Theory]
    [InlineData("q8_0", 1, 4, false)]
    [InlineData("q4_k", 3, 8, false)]
    [InlineData("q5_k", 2, 4, true)]
    [InlineData("q6_k", 4, 2, false)]
    [InlineData("q4_0", 2, 4, false)]
    [InlineData("q5_0", 3, 2, true)]
    [InlineData("iq4_xs", 3, 2, false)]
    [InlineData("iq4_xs", 2, 4, true)]
    [InlineData("mxfp4", 1, 4, false)]
    [InlineData("mxfp4", 5, 4, false)]
    public void IntDotExactActivations(string fmt, int t, int s, bool perSlot) => Run(fmt, t, s, perSlot, "random", exactInt8: true);

    /// <summary>
    /// Activations exactly representable in 8 bits per block above the matvec range: where K-quant experts run on the expert-grouped
    /// int8 MMA GEMM (CUDA, <see cref="Int8Gemm"/>) it must match as tightly as the f16 paths (#1874).
    /// </summary>
    [Theory]
    [InlineData("q4_k", 70, 2, false, "one")]
    [InlineData("q4_k", 70, 2, false, "few")]
    [InlineData("q4_k", 70, 4, true, "random")]
    [InlineData("q5_k", 70, 4, false, "random")]
    [InlineData("q6_k", 70, 4, false, "random")]
    public void Int8GemmExactActivations(string fmt, int t, int s, bool perSlot, string pattern)
    {
        Gpu.Require();
        Assert.SkipUnless(Int8Gemm(fmt, 512), "The expert-grouped int8 MMA GEMM does not serve these experts on this device.");
        Run(fmt, t, s, perSlot, pattern, exactInt8: true);
    }

    /// <summary>The same at K = 96, where the quantized rows of odd tokens or items are only 8-byte aligned (#517): moe_mmvq, MXFP4 repacked (N a multiple of 16) and not.</summary>
    [Theory]
    [InlineData("q8_0", 3, 2, false, 96)]
    [InlineData("q8_0", 2, 4, true, 96)]
    [InlineData("q4_0", 3, 2, false, 96)]
    [InlineData("q5_0", 2, 2, true, 96)]
    [InlineData("iq4_nl", 3, 2, false, 96)]
    [InlineData("mxfp4", 3, 2, false, 96)]
    [InlineData("mxfp4", 2, 4, true, 96)]
    [InlineData("mxfp4", 3, 2, false, 90)]
    public void IntDotUnalignedRows(string fmt, int t, int s, bool perSlot, int n) => Run(fmt, t, s, perSlot, "random", N: n, K: 96, exactInt8: true);

    /// <summary>
    /// Steps above the per-item matvec range and up to 12 items per expert (direct path: MXFP4, Q8_0, FP8) or one per expert
    /// (staged path: the other formats, here with 64 experts) run the expert-grouped skinny GEMM (16-row expert tiles; an expert
    /// with more items gets several): per-slot and shared activation rows, all experts or a few busy ones, and N of 80 (a partial
    /// 32-row weight tile of the direct path).
    /// </summary>
    [Theory]
    [InlineData("bf16", 10, false, "random", 96, 64)]
    [InlineData("f16", 10, true, "random", 96, 64)]
    [InlineData("q4_k", 10, false, "few", 96, 64)]
    [InlineData("mxfp4", 20, false, "random", 96, 8)]
    [InlineData("mxfp4", 20, true, "few", 96, 8)]
    [InlineData("mxfp4", 24, false, "random", 80, 8)]
    [InlineData("q8_0", 20, true, "random", 96, 8)]
    [InlineData("f8e4m3_b128", 20, false, "random", 96, 8)]
    public void ExpertGroupedSkinny(string fmt, int t, bool perSlot, string pattern, int n, int experts)
        => Run(fmt, t, 4, perSlot, pattern, experts, n, fmt == "q4_k" ? 512 : 1024);

    public static IEnumerable<object[]> FormatCases()
    {
        foreach (var fmt in new[] { "f32", "f16", "bf16", "q8_0", "q4_0", "q5_0", "q4_k", "q5_k", "q6_k", "mxfp4" })
        {
            foreach (var t in new[] { 1, 3, 70 })
            {
                yield return [fmt, t];
            }
        }
    }

    [Theory]
    [MemberData(nameof(FormatCases))]
    public void WeightFormat(string fmt, int t) => Run(fmt, t, 4, false, "random");

    [Theory]
    [InlineData(1, 1)]
    [InlineData(1, 2)]
    [InlineData(1, 8)]
    [InlineData(3, 2)]
    [InlineData(3, 8)]
    [InlineData(5, 4)]
    [InlineData(70, 1)]
    [InlineData(70, 2)]
    [InlineData(70, 8)]
    public void TopKValues(int t, int s) => Run("q4_k", t, s, false, "random");

    [Theory]
    [InlineData(1, 4)]
    [InlineData(3, 4)]
    [InlineData(70, 4)]
    [InlineData(70, 8)]
    public void PerSlotInput(int t, int s) => Run("q4_k", t, s, true, "random");

    [Theory]
    [InlineData("f16", 70, "few")]
    [InlineData("q4_k", 70, "few")]
    [InlineData("q4_k", 70, "one")]
    [InlineData("q6_k", 20, "few")]
    [InlineData("f32", 40, "one")]
    public void ExpertsWithoutTokens(string fmt, int t, string pattern) => Run(fmt, t, 2, false, pattern);

    [Theory]
    [InlineData(64, 24, 256)]
    [InlineData(16, 130, 256)]
    [InlineData(32, 33, 512)]
    [InlineData(4, 200, 288)]
    public void ShapeVariants(int E, int N, int K) => Run(K % 256 == 0 ? "q4_k" : "q8_0", 70, 3, false, "random", E, N, K);

    /// <summary>
    /// With the expert-grouped skinny GEMM above it the per-item matvec serves up to a quarter of the expert count of items, the
    /// skinny GEMM (staged for Q4_K) up to one item per expert, gemm_cm2 above: 128 experts x 8 slots (24 items on the matvec, 40
    /// and 96 on the skinny GEMM, 136 on gemm_cm2) and 32 experts x 4 slots (8 / 12 / 36 items).
    /// </summary>
    [Theory]
    [InlineData(128, 8, 3)]
    [InlineData(128, 8, 5)]
    [InlineData(128, 8, 12)]
    [InlineData(128, 8, 17)]
    [InlineData(32, 4, 2)]
    [InlineData(32, 4, 3)]
    [InlineData(32, 4, 9)]
    public void MatvecRangeFollowsExpertCount(int E, int s, int t) => Run("q4_k", t, s, false, "random", E, 96, 512);

    /// <summary>
    /// Multi-head latent attention's absorbed projections: one "expert" per head, every head selected once per row (ids = head index),
    /// f16 per-head matrices with small output sizes.
    /// </summary>
    [Theory]
    [InlineData(16, 512, 128, 1)]
    [InlineData(16, 128, 512, 1)]
    [InlineData(16, 512, 128, 40)]
    [InlineData(16, 128, 512, 40)]
    [InlineData(4, 384, 64, 27)]
    [InlineData(4, 64, 384, 27)]
    public void LatentHeadProjections(int heads, int N, int K, int t)
    {
        Gpu.Require();
        var tg = new TG();
        var x = tg.InF("x", TG.T, heads, K);
        var ids = tg.In("ids", DataType.I32, TG.T, heads);
        var w = tg.RandW("w", DataType.F16, 1f, heads, N, K);
        tg.B.Output("y", tg.B.Emit1("MatMulId", [x, w, ids]));
        int[] headIds = [.. Enumerable.Range(0, t * heads).Select(i => i % heads)];
        int items = t * heads;
        Diff.Check("MatMulId.heads", tg.B.Build(), new Step(t, 0, (x, Rnd.F((long)items * K, 3)), (ids, headIds)),
            atol: Atol(items), rtol: Rtol(items), maxTokens: 128, what: $"H={heads} N={N} K={K} T={t}");
    }

    /// <summary>
    /// One ids tensor shared by a product that stays on the per-item matvec (K not a multiple of 32, no tensor-core path) and one that
    /// takes the grouped GEMM at the same item count: the GEMM must get its own routing launch.
    /// </summary>
    [Fact]
    public void SharedIdsWithDifferentPaths()
    {
        Gpu.Require();
        int E = 8;
        int K = 48;
        int H = 256;
        int S = 2;
        int t = 40;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var ids = tg.In("ids", DataType.I32, TG.T, S);
        var up = tg.RandW("up", DataType.F16, 0.1f, E, H, K);
        var down = tg.RandW("down", DataType.F16, 0.1f, E, K, H);
        var h = tg.B.Emit1("MatMulId", [x, up, ids]);
        tg.B.Output("d", tg.B.Emit1("MatMulId", [h, down, ids]));
        Diff.Check("MatMulId.paths", tg.B.Build(), new Step(t, 0, (x, Rnd.F(t * K, 3)), (ids, Ids("random", t, S, E))),
            atol: Atol(t * S), rtol: Rtol(t * S), maxTokens: 128);
    }

    /// <summary>
    /// One ids tensor shared by an up projection on the integer-dot expert matvec (a K-quant, which serves up to 128 items) and a down
    /// projection in a format without int-dot (Q5_1, grouped GEMM from 17 items; Gemma 4 26B-A4B UD-Q4_K_XL): at 48 items the down GEMM
    /// needs a routing launch of its own, the up projection's runs only above 128 items.
    /// </summary>
    [Theory]
    [InlineData(6)]
    [InlineData(2)]
    [InlineData(20)]
    public void SharedIdsWithIntDotAndGroupedProducts(int t)
    {
        Gpu.Require();
        int E = 16;
        int K = 256;
        int H = 128;
        int S = 8;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var ids = tg.In("ids", DataType.I32, TG.T, S);
        var up = tg.RandW("up", DataType.Q4_K, 0.1f, E, H, K);
        var down = tg.RandW("down", DataType.Q5_1, 0.1f, E, K, H);
        var h = tg.B.Emit1("MatMulId", [x, up, ids]);                    // [T, S, H]
        tg.B.Output("d", tg.B.Emit1("MatMulId", [h, down, ids]));        // per-slot input -> [T, S, K]
        Diff.Check("MatMulId.intdot+grouped", tg.B.Build(), new Step(t, 0, (x, Rnd.F(t * K, 3)), (ids, Ids("random", t, S, E))),
            atol: 1.0, rtol: 5e-2, maxTokens: 128, what: $"T={t}");
    }

    /// <summary>
    /// The Gemma 4 MoE block shape of <see cref="SharedIdsWithIntDotAndGroupedProducts"/>: a fused gate/up projection (int-dot) whose
    /// halves feed the activation, a Q5_1 down projection (grouped GEMM), the routing weights and the sum over the slots. 40 and 200
    /// tokens (20 / 100 items per expert) take the grouped GEMMs' 32- and 64-item tiles: on Metal 4 the dual halves launch with the
    /// SiLU·Mul store and the down projection with the router weight in its store (#1141).
    /// </summary>
    [Theory]
    [InlineData(6)]
    [InlineData(20)]
    [InlineData(40)]
    [InlineData(200)]
    public void FusedGateUpWithGroupedDown(int t)
    {
        Gpu.Require();
        int E = 16;
        int K = 256;
        int H = 192;
        int S = 8;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var ids = tg.In("ids", DataType.I32, TG.T, S);
        var slotWeights = tg.InF("sw", TG.T, S, 1);
        var gateUp = tg.B.Emit1("MatMulId", [x, tg.RandW("gate_up", DataType.Q4_K, 0.1f, E, 2 * H, K), ids]);   // [T, S, 2H]
        var act = tg.B.Mul(tg.B.Silu(tg.B.Slice(gateUp, 2, 0, H)), tg.B.Slice(gateUp, 2, H, H));
        var down = tg.B.Emit1("MatMulId", [act, tg.RandW("down", DataType.Q5_1, 0.1f, E, K, H), ids]);        // [T, S, K]
        var summed = tg.B.Emit1("ReduceSum", [tg.B.Permute(tg.B.Mul(down, slotWeights), 0, 2, 1)]);              // [T, K, 1]
        tg.B.Output("y", summed);
        Diff.Check("MatMulId.gemma4", tg.B.Build(), new Step(t, 0, (x, Rnd.F(t * K, 3)), (ids, Ids("random", t, S, E)), (slotWeights, Rnd.F(t * S, 1))),
            atol: 1.0, rtol: 5e-2, maxTokens: 256, what: $"T={t}");
    }

    /// <summary>
    /// Two gpt-oss-style expert blocks (fused MXFP4 gate / up halves, down projection, weighted slot sum) on one routing, the second
    /// reading the RmsNorm of the first's sum, with every seventh token's activations 300 times larger: the dual gate / up gemm_cm2
    /// stores the down projection's expert-sorted f16 rows itself (MOE_Y16, #66), flags the rows whose products reach past 2^15 and
    /// moe_range_fixup stores those scaled; the second block's products are all small, and the fix-up must clear the scale words the
    /// first block left. 300 and 600 tokens (150 / 300 items per expert) take the grouped gemm_cm2 tiles. The Vulkan form of
    /// <c>CudaCodeTests.NativeMoeSortedStoreScalesLargeRows</c>. A row the fix-up skips keeps f16 infinities, a row scaled twice or
    /// left with a stale word is off by its power-of-two factor.
    /// </summary>
    [Theory]
    [InlineData(300)]
    [InlineData(600)]
    public void SortedStoreScalesLargeRows(int t)
    {
        Gpu.Require();
        const int E = 8, S = 4, K = 576, H = 192;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var ids = tg.In("ids", DataType.I32, TG.T, S);
        var weights = tg.InF("weights", TG.T, S, 1);
        Value Block(string name, Value input)
        {
            var gateUp = tg.B.Emit1("MatMulId", [input, tg.RandW(name + "gate_up", DataType.MXFP4, 0.1f, E, 2 * H, K), ids]);
            var act = tg.B.Mul(tg.B.Silu(tg.B.Slice(gateUp, 2, 0, H)), tg.B.Slice(gateUp, 2, H, H));
            var down = tg.B.Emit1("MatMulId", [act, tg.RandW(name + "down", DataType.MXFP4, 0.1f, E, K, H), ids]);
            return tg.B.Reshape(tg.B.Emit1("ReduceSum", [tg.B.Permute(tg.B.Mul(down, weights), 0, 2, 1)]), 0, K);
        }

        var first = Block("b1.", x);
        var norm = tg.B.Emit1("RmsNorm", [first, tg.RandW("norm", DataType.F32, 1f, K)], Attributes.From(("eps", 1e-6f)));
        tg.B.Output("y1", first);
        tg.B.Output("y2", Block("b2.", norm));
        var xs = new float[t * K];
        for (int i = 0; i < xs.Length; i++)
        {
            xs[i] = MathF.Sin(i * 0.37f) * (i / K % 7 == 0 ? 300f : 1f);
        }

        // The large rows' sums (~1e4) add products of f16-rounded activations (relative 2^-11; the gate / up input rows reach ~300)
        // with heavy cancellation: errors up to ~1.2e3 on either store (the f32 store and gather give the same values); a row left
        // scaled, scaled twice or with infinities is off by its power-of-two factor (~1e4) or not finite.
        Diff.Check("MatMulId.sorted-store", tg.B.Build(),
            new Step(t, 0, (x, xs), (ids, Ids("random", t, S, E)), (weights, Rnd.F((long)t * S, 5))),
            atol: 2500.0, rtol: 5e-2, maxTokens: 640, what: $"T={t}");
    }

    /// <summary>Two expert products on one ids tensor followed by a second block with other ids (routing is recomputed).</summary>
    [Fact]
    public void ChainedBlocks()
    {
        Gpu.Require();
        int E = 8;
        int K = 256;
        int H = 256;
        int S = 2;
        int t = 40;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var ids = tg.In("ids", DataType.I32, TG.T, S);
        var ids2 = tg.In("ids2", DataType.I32, TG.T, S);
        var up = tg.RandW("up", DataType.Q4_K, 0.1f, E, H, K);
        var down = tg.RandW("down", DataType.Q4_K, 0.1f, E, K, H);
        var h = tg.B.Emit1("MatMulId", [x, up, ids]);                    // [T, S, H]
        var d = tg.B.Emit1("MatMulId", [h, down, ids]);                  // per-slot input -> [T, S, K]
        var h2 = tg.B.Emit1("MatMulId", [x, up, ids2]);
        tg.B.Output("d", d); tg.B.Output("h2", h2);
        // 80 items: the integer-dot expert matvec quantizes both blocks' activations to 8 bits; the second block's error
        // comes on top of the first's.
        Diff.Check("MatMulId.chain", tg.B.Build(), new Step(t, 0, (x, Rnd.F(t * K, 3)), (ids, Ids("random", t, S, E)), (ids2, Ids("few", t, S, E))),
            atol: 1.0, rtol: 5e-2, maxTokens: 128);
    }

    /// <summary>
    /// A gated expert block (gate and up share x and the routing, so the grouped GEMMs share one expert-sorted f16 copy of x; down
    /// reads the per-slot activations, gathered again) with an odd expert count, an output width that is no multiple of the
    /// column tile (except for K-quants), token counts that are no multiple of the expert tiles, and experts without tokens. A second product on other
    /// ids re-reads x.
    /// </summary>
    [Theory]
    [InlineData("q4_k", 7, 256, 97, "random")]
    [InlineData("q4_k", 7, 256, 61, "few")]
    [InlineData("mxfp4", 5, 96, 97, "random")]
    [InlineData("mxfp4", 9, 160, 45, "few")]
    [InlineData("f16", 3, 80, 130, "one")]
    [InlineData("q8_0", 11, 96, 200, "random")]
    public void GatedBlockSortedActivations(string fmt, int E, int N, int t, string pattern)
    {
        Gpu.Require();
        const int K = 256;
        const int S = 3;
        var tg = new TG();
        var type = DataType.Get(fmt);
        var x = tg.InF("x", TG.T, K);
        var ids = tg.In("ids", DataType.I32, TG.T, S);
        var ids2 = tg.In("ids2", DataType.I32, TG.T, S);
        var gate = tg.B.Emit1("MatMulId", [x, tg.RandW("gate", type, 0.1f, E, N, K), ids]);
        var up = tg.B.Emit1("MatMulId", [x, tg.RandW("up", type, 0.1f, E, N, K), ids]);
        var act = tg.B.Mul(tg.B.Silu(gate), up);                                                       // [T, S, N]
        var down = tg.B.Emit1("MatMulId", [act, tg.RandW("down", type, 0.1f, E, K, N), ids]);         // [T, S, K]
        var again = tg.B.Emit1("MatMulId", [x, tg.RandW("again", type, 0.1f, E, N, K), ids2]);
        tg.B.Output("down", down);
        tg.B.Output("again", again);
        Diff.Check("MatMulId.block." + fmt, tg.B.Build(),
            new Step(t, 0, (x, Rnd.F((long)t * K, 3)), (ids, Ids(pattern, t, S, E)), (ids2, Ids("random", t + 1, S, E))),
            atol: 1.0, rtol: 5e-2, maxTokens: 256, what: $"E={E} N={N} T={t} ids={pattern}");
    }

    /// <summary>
    /// MXFP4 experts in the aligned split layout (output rows a multiple of 16 per expert) and in the file layout (not a multiple of
    /// 16), on the per-item matvec, the integer-dot matvec and the grouped GEMM.
    /// </summary>
    [Theory]
    [InlineData(5, 48, 1)]
    [InlineData(5, 48, 20)]
    [InlineData(5, 48, 90)]
    [InlineData(3, 40, 1)]
    [InlineData(3, 40, 90)]
    [InlineData(32, 288, 64)]
    public void Mxfp4ExpertLayouts(int E, int N, int t) => Run("mxfp4", t, 4, false, "random", E, N, 320);

    /// <summary>
    /// Per-expert biases (gpt-oss): Add(MatMulId, GatherAxis(bias, ids)) inside an elementwise group, which reads the gathered
    /// rows in place.
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(70)]
    public void ExpertBiasInElementwiseGroup(int t)
    {
        Gpu.Require();
        const int E = 6;
        const int N = 64;
        const int K = 128;
        const int S = 2;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var ids = tg.In("ids", DataType.I32, TG.T, S);
        var y = tg.B.Emit1("MatMulId", [x, tg.RandW("w", DataType.F16, 0.1f, E, N, K), ids]);
        var bias = tg.B.Emit1("GatherAxis", [tg.RandW("b", DataType.F32, 1f, E, N), ids], Attributes.From(("axis", 0L)));
        tg.B.Output("y", tg.B.Silu(tg.B.Add(y, bias)));
        Diff.Check("MatMulId.bias", tg.B.Build(), new Step(t, 0, (x, Rnd.F((long)t * K, 3)), (ids, Ids("random", t, S, E))),
            atol: Atol(t * S), rtol: Rtol(t * S), maxTokens: 128, what: $"T={t}");
    }

    /// <summary>
    /// An expert product whose only reader adds the routed experts' bias rows (gpt-oss's fused gate / up projection, read by two
    /// strided halves afterwards): the grouped GEMMs (skinny and gemm_cm2, 32- to 128-row tiles) add the bias in their store, the
    /// per-item matvecs run a separate Add.
    /// </summary>
    [Theory]
    [InlineData("mxfp4", 1)]
    [InlineData("mxfp4", 12)]
    [InlineData("mxfp4", 40)]
    [InlineData("mxfp4", 300)]
    [InlineData("bf16", 30)]
    [InlineData("q4_k", 120)]
    public void ExpertBiasEpilogue(string fmt, int t)
    {
        Gpu.Require();
        const int E = 8, S = 4, K = 256, H = 96;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var ids = tg.In("ids", DataType.I32, TG.T, S);
        var product = tg.B.Emit1("MatMulId", [x, tg.RandW("gate_up", DataType.Get(fmt), 0.1f, E, 2 * H, K), ids]);   // [T, S, 2H]
        var bias = tg.B.Emit1("GatherAxis", [tg.RandW("b", DataType.F32, 1f, E, 2 * H), ids], Attributes.From(("axis", 0L)));
        var biased = tg.B.Add(product, bias);
        tg.B.Output("y", tg.B.Mul(tg.B.Silu(tg.B.Slice(biased, 2, 0, H)), tg.B.Slice(biased, 2, H, H)));
        Diff.Check("MatMulId.bias-epilogue." + fmt, tg.B.Build(), new Step(t, 0, (x, Rnd.F((long)t * K, 3)), (ids, Ids("random", t, S, E))),
            atol: 1.0, rtol: 5e-2, maxTokens: 320, what: $"T={t}");
    }

    /// <summary>
    /// A whole routed-expert block: gate and up products with per-expert biases and their activation (the dual expert matvec at
    /// decode sizes), the down product with its bias, scaled by the router weights and summed over the slots (the slot-sum expert
    /// matvec), on decode and prefill batch sizes.
    /// </summary>
    [Theory]
    [InlineData("mxfp4", 4, 1)]
    [InlineData("mxfp4", 4, 3)]
    [InlineData("mxfp4", 4, 70)]
    [InlineData("q4_k", 8, 1)]
    [InlineData("q4_k", 8, 9)]
    [InlineData("q8_0", 2, 5)]
    [InlineData("mxfp4", 4, 150)]
    [InlineData("mxfp4", 4, 520)]
    [InlineData("bf16", 4, 90)]
    [InlineData("q4_k", 8, 200)]
    public void RoutedExpertBlock(string fmt, int s, int t)
    {
        Gpu.Require();
        const int E = 12;
        const int N = 256;
        const int K = 512;
        var tg = new TG();
        var type = DataType.Get(fmt);
        var x = tg.InF("x", TG.T, K);
        var ids = tg.In("ids", DataType.I32, TG.T, s);
        var weights = tg.InF("weights", TG.T, s, 1);
        Value Bias(string name, int n) => tg.B.Emit1("GatherAxis", [tg.RandW(name, DataType.F32, 0.5f, E, n), ids], Attributes.From(("axis", 0L)));
        var gate = tg.B.Add(tg.B.Emit1("MatMulId", [x, tg.RandW("gate", type, 0.1f, E, N, K), ids]), Bias("gate_b", N));
        var up = tg.B.Add(tg.B.Emit1("MatMulId", [x, tg.RandW("up", type, 0.1f, E, N, K), ids]), Bias("up_b", N));
        var act = tg.B.Mul(tg.B.Silu(gate), up);                                                                    // [T, S, N]
        var down = tg.B.Add(tg.B.Emit1("MatMulId", [act, tg.RandW("down", type, 0.1f, E, K, N), ids]), Bias("down_b", K));
        var summed = tg.B.Emit1("ReduceSum", [tg.B.Permute(tg.B.Mul(down, weights), 0, 2, 1)]);                    // [T, K, 1]
        tg.B.Output("y", summed);

        // Above the matvec's 128 items, K-quant experts may run on CUDA's expert-grouped int8 MMA GEMM, whose q8_1 activations of
        // all three products add up to |d| ~3.1 on outputs ~11 (#1877); the GEMM's arithmetic is checked by Int8GemmExactActivations.
        double atol = t * s > 128 && Int8Gemm(fmt, K) ? 5.0 : 2.0;
        Diff.Check("MatMulId.routed." + fmt, tg.B.Build(),
            new Step(t, 0, (x, Rnd.F((long)t * K, 3)), (ids, Ids("random", t, s, E)), (weights, Rnd.F((long)t * s, 5))),
            atol: atol, rtol: 5e-2, maxTokens: 640, what: $"S={s} T={t}");
    }

    /// <summary>
    /// <see cref="RoutedExpertBlock"/> with every seventh token's activations 100 times larger, so many of its gated products reach
    /// past 2^15: the down projection's expert-sorted f16 rows of those items are stored scaled (the ranged gather) and must still give
    /// the f32 products. Separate gate / up products never reach the hand-written grouped GEMM, so the CUDA gate / up GEMM's sorted f16
    /// store and its fix-up are covered by <c>CudaCodeTests.NativeMoeSortedStoreScalesLargeRows</c> (fused gate / up halves).
    /// </summary>
    [Theory]
    [InlineData("mxfp4", 4, 70)]
    [InlineData("mxfp4", 4, 300)]
    [InlineData("bf16", 4, 90)]
    public void RoutedExpertBlockLargeActivations(string fmt, int s, int t)
    {
        Gpu.Require();
        const int E = 12;
        const int N = 256;
        const int K = 512;
        var tg = new TG();
        var type = DataType.Get(fmt);
        var x = tg.InF("x", TG.T, K);
        var ids = tg.In("ids", DataType.I32, TG.T, s);
        var weights = tg.InF("weights", TG.T, s, 1);
        var gate = tg.B.Emit1("MatMulId", [x, tg.RandW("gate", type, 0.1f, E, N, K), ids]);
        var up = tg.B.Emit1("MatMulId", [x, tg.RandW("up", type, 0.1f, E, N, K), ids]);
        var act = tg.B.Mul(tg.B.Silu(gate), up);                                                                    // [T, S, N]
        var down = tg.B.Emit1("MatMulId", [act, tg.RandW("down", type, 0.1f, E, K, N), ids]);
        var summed = tg.B.Emit1("ReduceSum", [tg.B.Permute(tg.B.Mul(down, weights), 0, 2, 1)]);                    // [T, K, 1]
        tg.B.Output("y", summed);
        var xs = Rnd.F((long)t * K, 3);
        for (int row = 0; row < t; row += 7)
        {
            for (int c = 0; c < K; c++)
            {
                xs[(long)row * K + c] *= 100f;
            }
        }

        // The large rows' outputs (~1e4) sum products rounded to f16 (relative 2^-11) with cancellation: errors up to ~150 (the
        // ranged gather alike); a row left scaled or scaled twice is off by its power-of-two factor (thousands).
        Diff.Check("MatMulId.routed-large." + fmt, tg.B.Build(),
            new Step(t, 0, (x, xs), (ids, Ids("random", t, s, E)), (weights, Rnd.F((long)t * s, 5))),
            atol: 400.0, rtol: 5e-2, maxTokens: 640, what: $"S={s} T={t}");
    }

    /// <summary>
    /// A routed expert block whose sum feeds the residual Add and the next RmsNorm through a Reshape, as in gpt-oss, on every product
    /// path (int-dot matvec, skinny, grouped GEMMs) and row count.
    /// </summary>
    [Theory]
    [InlineData("mxfp4", 4, 1)]
    [InlineData("mxfp4", 4, 4)]
    [InlineData("mxfp4", 4, 64)]
    [InlineData("mxfp4", 4, 300)]
    [InlineData("q4_k", 8, 1)]
    [InlineData("q4_k", 8, 40)]
    [InlineData("bf16", 4, 90)]
    public void RoutedExpertSumIntoResidualNorm(string fmt, int s, int t)
    {
        Gpu.Require();
        const int E = 12;
        const int N = 256;
        const int K = 512;
        var tg = new TG();
        var type = DataType.Get(fmt);
        var x = tg.InF("x", TG.T, K);
        var residual = tg.InF("residual", TG.T, K);
        var ids = tg.In("ids", DataType.I32, TG.T, s);
        var weights = tg.InF("weights", TG.T, s, 1);
        var gate = tg.B.Emit1("MatMulId", [x, tg.RandW("gate", type, 0.1f, E, N, K), ids]);
        var up = tg.B.Emit1("MatMulId", [x, tg.RandW("up", type, 0.1f, E, N, K), ids]);
        var act = tg.B.Mul(tg.B.Silu(gate), up);                                                                    // [T, S, N]
        var down = tg.B.Emit1("MatMulId", [act, tg.RandW("down", type, 0.1f, E, K, N), ids]);
        var summed = tg.B.Emit1("ReduceSum", [tg.B.Permute(tg.B.Mul(down, weights), 0, 2, 1)]);                    // [T, K, 1]
        var h = tg.B.Add(residual, tg.B.Reshape(summed, 0, K));
        var norm = tg.B.RmsNorm(h, tg.WF("nw", Rnd.F(K, 7, 1f), K), 1e-6f);
        tg.B.Output("h", h);
        tg.B.Output("y", norm);

        // Above the matvec's 128 items, K-quant experts may run on CUDA's expert-grouped int8 MMA GEMM, whose q8_1 activations of
        // all three products reach |d| ~2.6 on h ~9 (#1878); the GEMM's arithmetic is checked by Int8GemmExactActivations.
        double atol = t * s > 128 && Int8Gemm(fmt, K) ? 4.0 : 2.0;
        Diff.Check("MatMulId.sum-residual." + fmt, tg.B.Build(),
            new Step(t, 0, (x, Rnd.F((long)t * K, 3)), (residual, Rnd.F((long)t * K, 4)), (ids, Ids("random", t, s, E)), (weights, Rnd.F((long)t * s, 5))),
            atol: atol, rtol: 5e-2, maxTokens: 640, what: $"S={s} T={t}");
    }

    /// <summary>Two routed expert sums read by one residual Add group with an RmsNorm: one is summed there, the other keeps its launch.</summary>
    [Theory]
    [InlineData("mxfp4", 4, 64)]
    [InlineData("mxfp4", 4, 300)]
    [InlineData("bf16", 4, 90)]
    public void TwoRoutedExpertSumsIntoOneResidualNorm(string fmt, int s, int t)
    {
        Gpu.Require();
        const int E = 12;
        const int N = 256;
        const int K = 512;
        var tg = new TG();
        var type = DataType.Get(fmt);
        var x = tg.InF("x", TG.T, K);
        var residual = tg.InF("residual", TG.T, K);
        var ids = tg.In("ids", DataType.I32, TG.T, s);
        var weights = tg.InF("weights", TG.T, s, 1);
        Value Block(string p)
        {
            var gate = tg.B.Emit1("MatMulId", [x, tg.RandW(p + "gate", type, 0.1f, E, N, K), ids]);
            var up = tg.B.Emit1("MatMulId", [x, tg.RandW(p + "up", type, 0.1f, E, N, K), ids]);
            var act = tg.B.Mul(tg.B.Silu(gate), up);
            var down = tg.B.Emit1("MatMulId", [act, tg.RandW(p + "down", type, 0.1f, E, K, N), ids]);
            return tg.B.Reshape(tg.B.Emit1("ReduceSum", [tg.B.Permute(tg.B.Mul(down, weights), 0, 2, 1)]), 0, K);
        }

        var h = tg.B.Add(tg.B.Add(residual, Block("a")), Block("b"));
        var norm = tg.B.RmsNorm(h, tg.WF("nw", Rnd.F(K, 7, 1f), K), 1e-6f);
        tg.B.Output("h", h);
        tg.B.Output("y", norm);
        Diff.Check("MatMulId.two-sums." + fmt, tg.B.Build(),
            new Step(t, 0, (x, Rnd.F((long)t * K, 3)), (residual, Rnd.F((long)t * K, 4)), (ids, Ids("random", t, s, E)), (weights, Rnd.F((long)t * s, 5))),
            atol: 2.0, rtol: 5e-2, maxTokens: 640, what: $"S={s} T={t}");
    }
}
