using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>Average items per expert up to which the expert-grouped int4 decode GEMM serves the batches by default (#2768).</summary>
    private const int Q4zMoeDecodeItemsPerExpert = 4;

    /// <summary>
    /// (token, slot) items up to which the expert-grouped int4 decode GEMM (<c>gemm_q4z_moe_decode.cu</c>, #2768) serves the batches of the
    /// expert products over the Q4Z_G32 expert stacks <paramref name="w"/> (AWQ / compressed-tensors int4, group 32),
    /// as the expert-grouped skinny batches (<see cref="MoeSkinnyItems"/>: 16-row routing tiles), or 0 where it does not apply: the
    /// hand-written CUDA GEMMs' device and target, the grouped tensor-core GEMMs, rows of whole 128-value blocks (16-byte aligned), no
    /// batch-invariant GEMM forms. Each routing tile streams its expert's weight rows once into f16 MMAs, where gemm_cm2 read them through
    /// 32-row tiles: Qwen4-35B-A3B W4A16 on the RTX PRO 6000 (docs/benchmarks/2768.md). <c>SHARPLIGHT_Q4Z_MOE_DECODE=0</c> keeps gemm_cm2,
    /// <c>SHARPLIGHT_Q4Z_MOE_DECODE_ITEMS=n</c> sets the items per expert.
    /// </summary>
    private long Q4zMoeDecodeItems(TensorRef w, long k)
    {
        if (!(DiagnosticSwitches.Q4zMoeDecode ?? true) || !IsQ4zG32(w.Type) || !_opt.Has(DeviceFeatures.NativeGemmKQuant)
            || !_compiler.CompilesCuda(_opt.Target) || BatchInvariantGemmForms || k % 128 != 0 || w.ByteOffset % 16 != 0
            || !MoeTensorCoreGemm(w, k) || !DiagnosticSwitches.MoeGemm2 || SmallFragments || !DiagnosticSwitches.MoeSortedHalfActivations
            || !DiagnosticSwitches.SkinnyGemm || DiagnosticSwitches.MoeTile != 0)
        {
            return 0;
        }

        return (DiagnosticSwitches.Q4zMoeDecodeItemsPerExpert ?? Q4zMoeDecodeItemsPerExpert) * w.Shape[0];
    }

    /// <summary>
    /// The launch shape of the expert-grouped int4 decode GEMM over rows of <paramref name="k"/> values: weight fragments per warp, warps
    /// splitting K, row tiles per block, 32-value blocks per ring stage, ring stages and block tiles per block (a block walks that many of
    /// the routing tile's block tiles, so the routing words are read once for them). Stages of 8 blocks (160 bytes of each of a warp's 32
    /// rows) and 2 of them per warp: the harness's best of ~250 shapes (bench/s2768_moe, docs/benchmarks/2768.md). Long rows
    /// (Qwen4-35B-A3B's gate / up pair, K = 2,048) split K 2 ways (64 rows: 197 µs, 1.49 TB/s; 4 ways with 4-block stages 220 µs); short
    /// ones (its down projection, K = 512) keep K whole and walk 2 block tiles (64 rows: 105 µs, 1.41 TB/s). Compact experts
    /// (<paramref name="compact"/>, Q4Z_G32C, #2903) stage whole 256-value blocks (8 or 16 blocks of 32 values per stage).
    /// </summary>
    private static (int Fragments, int Split, int RowTiles, int StageBlocks, int Stages, int ColumnTiles) Q4zMoeDecodeConfig(long k, bool dual, bool compact)
    {
        if (DiagnosticSwitches.Q4zMoeDecodeConfig is [var rf, var ks, var rt, var sg, var stages, var ct] && (!dual || rf % 2 == 0)
            && (compact ? sg is 8 or 16 : sg is 4 or 8 or 16) && k / 32 % ((long)ks * sg) == 0)
        {
            return (rf, ks, rt, sg, stages, ct);
        }

        long blocks = k / 32;
        return blocks >= 32 && blocks % 16 == 0 ? (2, 2, 2, 8, 2, 1)
            : blocks % 8 == 0 ? (2, 1, 2, 8, 2, 2)
            : (2, 1, 2, 4, 2, 2);
    }

    /// <summary>Weight rows (outputs, of both matrices with <paramref name="dual"/>) of a block tile of <paramref name="shape"/>.</summary>
    private static long Q4zMoeBlockRows((int Fragments, int Split, int RowTiles, int StageBlocks, int Stages, int ColumnTiles) shape, bool dual)
        => 16L * (dual ? shape.Fragments / 2 : shape.Fragments) * shape.RowTiles;

    /// <summary>Dynamic shared memory of a block of <paramref name="shape"/>: each warp's ring (gemm_q4z_moe_decode.cu, Q4D_DYN_BYTES).</summary>
    private static int Q4zMoeSharedBytes((int Fragments, int Split, int RowTiles, int StageBlocks, int Stages, int ColumnTiles) shape)
    {
        int rowWords = shape.StageBlocks switch
        {
            4 => 20,
            8 => 44,
            _ => 84,
        };
        return shape.RowTiles * shape.Split * shape.Stages * shape.Fragments * 16 * rowWords * 4;
    }

    /// <summary>
    /// True when the expert-grouped int4 decode GEMM can run <paramref name="n"/> outputs (of both matrices with <paramref name="dual"/>) of
    /// rows of <paramref name="k"/> values: whole block tiles and a ring that fits the device's shared memory.
    /// </summary>
    private bool Q4zMoeDecodeFits(long n, long k, bool dual, bool compact)
    {
        var shape = Q4zMoeDecodeConfig(k, dual, compact);
        // The K split's partial sums (one slot of 32 lanes' accumulators per warp past the first of a row tile) go over those warps' rings
        // (#2894, Q4D_RED_RING); only where a ring is smaller than a slot are they a static buffer on top of the rings.
        long slot = (long)shape.Fragments * (MoeSkinnyTile / 8) * 4 * 32 * 4;
        long warpRing = Q4zMoeSharedBytes(shape) / ((long)shape.RowTiles * shape.Split);
        long reduction = shape.Split > 1 && warpRing < slot ? shape.RowTiles * (shape.Split - 1) * slot : 0;
        return n % Q4zMoeBlockRows(shape, dual) == 0 && Q4zMoeSharedBytes(shape) + reduction <= _opt.MaxSharedMemory;
    }

    /// <summary>
    /// Emits the expert-grouped int4 decode GEMM (<see cref="Q4zMoeDecodeItems"/>) for the batches <paramref name="serves"/> accepts: the f16
    /// rows of x (per token, or per (token, slot) item when x is per slot) for the batches of <paramref name="matvecMaxItems"/> + 1 to
    /// <paramref name="maxItems"/> items, then one block per routing tile and group of block tiles over the routing in
    /// <paramref name="scratch"/>, storing <paramref name="epilogue"/> (the CUDA form of the group: <c>NM_EPI2</c> with
    /// <paramref name="w2"/>, <c>NM_EPI1</c>, or empty for the product) into item rows of <paramref name="y"/>. <paramref name="tables"/>: the
    /// epilogue's tables (the arguments after y).
    /// </summary>
    private void EmitQ4zMoeDecode(string label, Node[] nodes, Node node, TensorRef x, long xStride, long rowsPerLead, bool perSlot, TensorRef w, TensorRef? w2,
        TensorRef ids, TensorRef y, string epilogue, long n, long maxTiles, long matvecMaxItems, long maxItems, Func<Bindings, bool> serves,
        Func<Bindings, uint> tiles, TensorRef scratch, KernelArg scratchArg, TensorRef[] tables)
    {
        long k = w.Shape[2];
        long slots = ids.Shape[1];
        long rowsMax = x.Shape[0] * rowsPerLead;
        long minRows = Math.Min(rowsMax, perSlot ? matvecMaxItems + 1 : matvecMaxItems / slots + 1);
        long maxRows = Math.Min(rowsMax, perSlot ? maxItems : (maxItems + slots - 1) / slots);
        var halves = QuantizedActivations(label, nodes, node.Inputs[0], x, xStride, rowsPerLead, k, minRows, maxRows, ActivationCode.F16);
        bool dual = w2 is not null;
        bool compact = w.Type == ShaderTypes.Q4Z_G32C;
        var shape = Q4zMoeDecodeConfig(k, dual, compact);
        // The warp-specialized form (#2904): the default shape's K split summed inside each consumer warp (Q4D_KSV, same bits), four row
        // tiles per block, x at use, a persistent grid of two blocks per SM.
        var ws = Q4zMoeWarpSpecialized(n, k, dual, shape);
        var common = new (string, object)[]
        {
            ("K", k), ("N", n), ("Y_STRIDE", n), ("DUAL", dual ? 1 : 0), ("Q4D_FMT", compact ? 161 : 61), ("Q4D_NT", MoeSkinnyTile / 8), ("Q4D_RF", shape.Fragments),
            ("Q4D_SG", shape.StageBlocks), ("Q4D_STAGES", shape.Stages), ("EXPERT_BYTES", WeightRepacker.DeviceRowsBytes(w.Type, k, w.Shape[1]) + "ull"), ("S", slots),
            ("MAXTILES", maxTiles), ("X_TOKEN", perSlot ? 0 : 1), ("Q4D_XCG", DiagnosticSwitches.Q4zMoeDecodeXL1 ? 0 : 1),
        };
        (string, object)[] form = ws is { } wsShape
            ? [("Q4D_KS", 1), ("Q4D_RT", wsShape.RowTiles), ("Q4D_WS", 1), ("Q4D_WSB", 0), ("Q4D_WSP", 1), ("Q4D_MINB", 2), ("Q4D_XNT", 0), ("Q4D_KSV", shape.Split)]
            : [("Q4D_KS", shape.Split), ("Q4D_RT", shape.RowTiles)];
        var macros = WithRangeScales(Macros([.. common, .. form]), halves);
        int threads = ws is { } t ? 32 * (t.RowTiles + 1) : 32 * shape.Split * shape.RowTiles;
        int shared = ws is { } sh ? Q4zMoeSharedBytes(sh) : Q4zMoeSharedBytes(shape);
        var kernel = _compiler.CompileCuda("gemm_q4z_moe_decode.cu", epilogue, "gemm_q4z_moe_decode", threads, shared,
            _opt.Target, macros, _opt.Cache, null, _opt.Compile.CancellationToken);
        long blockTiles = n / Q4zMoeBlockRows(shape, dual);
        uint columns = (uint)Grid.Div(blockTiles, Math.Clamp(shape.ColumnTiles, 1, (int)blockTiles));
        KernelArg[] args = w2 is { } second
            ? [Pointer(halves), Pointer(w), Pointer(second), scratchArg, Pointer(y), .. tables.Select(Pointer), TokenArg(ids)]
            : [Pointer(halves), Pointer(w), scratchArg, Pointer(y), .. tables.Select(Pointer), TokenArg(ids)];
        TensorRef[] reads = w2 is { } r ? [halves, w, r, scratch, .. tables] : [halves, w, scratch, .. tables];
        Func<Bindings, Grid> grid = ws is not null ? _ => new Grid((uint)(2 * _opt.ComputeUnits), 1) : b => new Grid(columns, tiles(b));
        Emit($"{label} q4z decode", nodes, [new KernelVariant(serves, kernel, grid)], args, reads, [y]);
    }

    /// <summary>
    /// The shape of the warp-specialized form of the expert-grouped int4 decode GEMM (#2904, <c>SHARPLIGHT_Q4Z_MOE_DECODE_WS=1</c>) for
    /// <paramref name="n"/> outputs of rows of <paramref name="k"/> values with the default form's <paramref name="shape"/>, or null where
    /// it is off or does not apply (the SM count unknown, not whole 4-row-tile blocks, a ring past the device's shared memory): Q4D_KS 1
    /// with the default's K split as Q4D_KSV, 4 row tiles (consumer warps) of 2 ring stages, one producer warp.
    /// </summary>
    private (int Fragments, int Split, int RowTiles, int StageBlocks, int Stages, int ColumnTiles)? Q4zMoeWarpSpecialized(long n, long k, bool dual,
        (int Fragments, int Split, int RowTiles, int StageBlocks, int Stages, int ColumnTiles) shape)
    {
        if (DiagnosticSwitches.Q4zMoeDecodeWarpSpecialized is not true || _opt.ComputeUnits <= 0 || shape.Fragments != 2)
        {
            return null;
        }

        var ws = (shape.Fragments, 1, 4, shape.StageBlocks, 2, 1);
        bool fits = n % Q4zMoeBlockRows(ws, dual) == 0 && k / 32 / shape.StageBlocks % shape.Split == 0
            && Q4zMoeSharedBytes(ws) + 2048 <= _opt.MaxSharedMemory;
        return fits ? ws : null;
    }
}
