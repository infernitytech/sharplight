using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// Large products of two activations (BatchMatMul / bmm, #464) on the tensor cores: both operands are split per call into the
/// row-scaled f16 forms of the split-f16 GEMM (<c>split_strided</c>, data.slang), then gemm_cm2 runs with <c>GEMM_SPLIT</c> as for
/// a matmul on f32 constant weights: hi·hi + hi·lo + lo·hi under strict precision, the hi parts only (one product, TF32 class)
/// under <see cref="MatrixPrecision.Fast"/>. Apple GPUs (8x8 fragments only) run gemm_cm2's <c>GEMM_FRAG8</c> form under the conditions of the
/// weight matmuls' split GEMM (<see cref="SplitHalfGemmDevice"/>: fast precision unless <c>SHARPLIGHT_GEMM_SPLIT_FRAG8</c> says otherwise, #1000).
/// </summary>
internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Least work (M x N x K multiply-adds) a bmm needs for the split-f16 GEMM: the two split passes cost 3-5 us each, so smaller
    /// products stay on the f32 SIMT kernel (RTX PRO 4500, CUDA, benchmarks §246: 4096x512x64 59 -> 48 us and 1024x256x1024
    /// 44 -> 31 us strict, while 1024x64x1024 12.9 -> 15.5 us and 512x64x512 9.2 -> 14.3 us would lose; §21.5 had a split-bf16 GEMM
    /// lose at vit's attention sizes). It holds on Vulkan too (RTX PRO 6000, §246.5): the split passes overlap outside profiling, and
    /// 2048x64x1024 is even there.
    /// </summary>
    private const long BmmSplitHalfMinWork = 1L << 27;

    /// <summary>Shortest reduction the split-f16 bmm takes (shorter ones are dominated by the split passes and the stores).</summary>
    private const long BmmSplitHalfMinK = 64;

    /// <summary>Fewest rows and columns of a split-f16 bmm (the GEMM's tiles are 128 x 128 or 64 x 128).</summary>
    private const long BmmSplitHalfMinSide = 64;

    /// <summary>
    /// Compute units above which <see cref="BmmFewTilesLongK"/> products stay on the SIMT bmm under strict precision: its K split fills the
    /// device, while the GEMM's few tiles (M x N below about 2^20) each run three products over the whole K on one unit. 188 SMs
    /// (RTX PRO 6000, §246.5): 512x512x1024 +12 us of a 52 us Vulkan run and +8 of 41 us on CUDA, 8192x1024x64 +68 of 124 / +38 of 52 us;
    /// 1024x512x1024, whose SIMT bmm no longer splits K, gains 25 / 36 us. Not below: with 82 SMs (RTX PRO 4500, CUDA, §246.6) every
    /// such product with more than 64 columns gains (512x512x512 60 -> 41 us, 512x512x1024 46 -> 41, 512x1024x512 119 -> 74,
    /// 4096x512x64 59 -> 41); there <see cref="BmmNarrowTallLongK"/> applies instead.
    /// </summary>
    private const int BmmSplitHalfWideUnits = 128;

    /// <summary>Fewest rows of a <see cref="BmmNarrowTallLongK"/> product.</summary>
    private const long BmmNarrowTallMinRows = 8192;

    /// <summary>Most columns of a <see cref="BmmNarrowTallLongK"/> product: half of the GEMM's 128-column tile.</summary>
    private const long BmmNarrowMaxColumns = 64;

    /// <summary>
    /// Least M·N / (M + N) of a split-f16 bmm on 8x8 fragments (<see cref="SplitHalfFrag8"/>, Apple GPUs, #1000): the split passes
    /// cost (M + N)·K memory-bound value conversions, the single product saves time in proportion to M·N·K, so a narrow or short output
    /// keeps the SIMT bmm. On the M6 (docs/benchmarks/1000.md) converting an 8192 x 512 operand takes ~200 us, as long as the whole SIMT
    /// bmm of 8192x512x64 (220 us; split form 478 us); every shape at 241 or more gained (4096x512x256 415 -> 375 us, 1024x256x1024
    /// 208 -> 168, 7800x256x7800 10.8 -> 7.9 ms), every one at 128 or less lost (8192x512x128 425 -> 496 us, 64x512x8192 220 -> 362).
    /// <c>SHARPLIGHT_GEMM_SPLIT_FRAG8=1</c> (every product, accuracy before speed) skips the rule.
    /// </summary>
    private const long BmmFrag8MinSides = 192;

    /// <summary>
    /// Lowers bmm <paramref name="n"/> (y = <paramref name="alpha"/> · op(a) · op(b), strides as in <see cref="LowerBmm"/>) onto the
    /// split-f16 tensor-core GEMM when it applies: f32 products that keep f32 accuracy or run in fast precision, devices with the
    /// split GEMM (<see cref="SplitHalfGemmDevice"/>), a single batch of fixed shape, K in 32-value blocks and at least <see cref="BmmSplitHalfMinWork"/> multiply-adds.
    /// Batched products (attention heads) keep the SIMT kernel. Returns false (nothing emitted) otherwise.
    /// </summary>
    private bool TryLowerSplitHalfBmm(Node n, TensorRef a, TensorRef b, TensorRef y, long[] batchShape, long M, long N, long K,
        long sam, long sak, long sbk, long sbn, float alpha)
    {
        if (!DiagnosticSwitches.BmmSplitHalf || !_opt.Compile.SplitHalfMatMul || HalfActivations || !DiagnosticSwitches.GemmSplitHalf
            || !DiagnosticSwitches.Gemm2 || !SplitHalfGemmDevice || !_opt.Has(DeviceFeatures.Float16) || _opt.SubgroupSize != 32
            || y.Symbol is not null || batchShape.Any(d => d != 1) || K % 32 != 0 || K < BmmSplitHalfMinK || !y.IsDense
            || M < BmmSplitHalfMinSide || N < BmmSplitHalfMinSide || M * N * K < BmmSplitHalfMinWork)
        {
            return false;
        }

        bool fast = FastMatrixProducts;
        if (!fast && _opt.ComputeUnits > BmmSplitHalfWideUnits && BmmFewTilesLongK(M, N, K))
        {
            return false;
        }

        if (!fast && _opt.ComputeUnits is > 0 and <= BmmSplitHalfWideUnits && BmmNarrowTallLongK(M, N, K))
        {
            return false;
        }

        if (SplitHalfFrag8 && DiagnosticSwitches.GemmSplitFrag8 != "1" && M * N < BmmFrag8MinSides * (M + N))
        {
            return false;
        }

        long halves = fast ? 1 : 2;
        string form = fast ? "scaled-f16" : "split-f16";
        string label = $"bmm {n.Output.Name} [{M}x{K}x{N}] {form}";

        // x: the rows of op(a) in split_rows' layout, alpha folded into each row's inverse scale; W: the columns of op(b) as rows in
        // the host split's layout, their scales separate.
        var xs = Temp(DataType.U8, [M, 2 * halves * K + 16], null);
        var ws = Temp(DataType.U8, [N, 2 * halves * K], null);
        var scales = Temp(DataType.F32, [N], null);
        EmitSplitStrided(label + " a→" + form, n, a, xs, xs, M, K, sam, sak, x: true, alpha, fast);
        EmitSplitStrided(label + " b→" + form, n, b, ws, scales, N, K, sbn, sbk, x: false, 1f, fast);

        var macros = Macros(("WFMT", WeightFormat(DataType.F32)!.Value), ("K", K), ("N", N), ("X_STRIDE", K), ("Y_STRIDE", N),
            ("ROW_BYTES", 2 * halves * K + "ull"), ("GEMM_SPLIT", 1));
        if (fast)
        {
            macros["SPLIT_PARTS"] = "1";
        }

        if (SplitHalfFrag8)
        {
            // Apple GPUs (#1000): the 8x8-fragment form, tiles up to Frag8SplitTileRows tokens (Gemm2Variants), 32-value K blocks except
            // for the single product (Gemm2Macros).
            macros["GEMM_FRAG8"] = "1";
        }

        var plan = new MatMulPlan
        {
            Node = n,
            X = xs,
            W = ws,
            Y = y,
            N = N,
            K = K,
            XStride = K,
            RowsPerLead = 1,
            Macros = macros,
            Coop = true,
            WeightParts = ws,
            WeightScales = scales,
            WorkgroupMatrix = false,
            SplitRows = _ => 1,
        };
        Emit(label, [n], Gemm2Variants(plan, macros, _ => true),
            [Pointer(xs), Pointer(ws), Pointer(y), Pointer(scales), TokenArg(xs)], [xs, ws, scales], [y]);
        return true;
    }

    /// <summary>
    /// Whether a single-batch M x K x N product is a long K over few output tiles: the 64 x 64 tiles of the output fill less than half of
    /// the target, so the SIMT bmm splits K or (below 120 tiles) goes to smaller tiles.
    /// </summary>
    private bool BmmFewTilesLongK(long M, long N, long K) => K >= BmmSplitMinK && (long)Grid.Div(M, 64) * Grid.Div(N, 64) < TargetWorkgroups / 2;

    /// <summary>
    /// Whether a single-batch M x K x N product is narrow, tall and long: at most <see cref="BmmNarrowMaxColumns"/> columns (the
    /// split GEMM's 128-column tiles run half empty), at least <see cref="BmmNarrowTallMinRows"/> rows and K of at least
    /// <see cref="BmmSplitMinK"/> (the SIMT bmm splits K). Up to <see cref="BmmSplitHalfWideUnits"/> compute units the strict split form
    /// loses there: the split pass over a costs about as much as the SIMT bmm's whole run (RTX PRO 4500, 82 SMs, CUDA, §246.6:
    /// 8192x512x64 46 -> 49 us, 8192x1024x64 80 -> 97-106, 16384x512x64 92 -> 109, 8192x2048x64 218 -> 389), while 4096 rows,
    /// 128 columns, K = 256 or a narrow M (64x512x8192 46 -> 42 us) still gain. 188 SMs split 16384x512x64 profitably (§246.5).
    /// </summary>
    private static bool BmmNarrowTallLongK(long M, long N, long K) => K >= BmmSplitMinK && N <= BmmNarrowMaxColumns && M >= BmmNarrowTallMinRows;

    /// <summary>
    /// Emits <c>split_strided</c>: the <paramref name="rows"/> x <paramref name="k"/> matrix of <paramref name="src"/> (row stride
    /// <paramref name="rowStride"/>, value stride <paramref name="valueStride"/>) into split f16 rows <paramref name="dst"/>, in the
    /// activation layout (<paramref name="x"/>, scales inline, times <paramref name="alpha"/>) or the weight layout (scales into
    /// <paramref name="scales"/>).
    /// </summary>
    private void EmitSplitStrided(string label, Node n, TensorRef src, TensorRef dst, TensorRef scales, long rows, long k, long rowStride,
        long valueStride, bool x, float alpha, bool hiOnly)
    {
        var macros = Macros(("R", rows), ("K", k), ("SR", rowStride), ("SKS", valueStride), ("ROWS_FAST", rowStride == 1 && valueStride != 1),
            ("SPLIT_X", x), ("ALPHA", alpha));
        if (hiOnly)
        {
            macros["SPLIT_PARTS"] = "1";
        }

        var kernel = Lib("data.slang", "split_strided", AlignConversion(macros, null, 0, dst, k));
        Emit(label, [n], [Always(kernel, _ => new Grid(Grid.Div(rows, 32)))],
            [Pointer(src), Pointer(dst), Pointer(scales)], [src], x ? [dst] : [dst, scales]);
    }
}
