using System.Globalization;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// Weight matmuls on 8x8 subgroup matrices (<see cref="Runtime.DeviceFeatures.MatrixF16Small"/>, Metal simdgroup_matrix): the
/// <c>gemm_sg</c> tile (128 tokens x 32 rows or 64 x 64, see <see cref="SmallMatrixTiles"/>), split over K when the grid would leave
/// most of the GPU idle (partials into the split-K scratch, then <c>splitk_reduce</c>). It reads the shared f16 copy of x the tensor-core GEMMs read (row-ranged unless
/// <c>SHARPLIGHT_F16_RANGE=0</c>, so activations beyond f16's range stay finite; #312). With tensor operations
/// (<see cref="Runtime.DeviceFeatures.MatrixTensorOps"/>) a 64 x 128 tile multiplies on Metal 4 <c>matmul2d</c> (<c>GEMM_TM</c>).
/// </summary>
internal sealed partial class GraphLowerer
{
    /// <summary>Token rows and output columns of a <c>gemm_sg</c> tile.</summary>
    private readonly record struct SmallMatrixTile(long Rows, long Columns);

    /// <summary>
    /// The <c>gemm_sg</c> tiles, preferred first: on simdgroup matrices 128 x 32 (4 SIMD-groups over the tokens: a K step dequantizes 32
    /// weight rows for 128 tokens) and 64 x 64 for row counts the taller tile would pad more (#788, see <see cref="SmallMatrixTileFor"/>);
    /// one 64 x 128 tile with tensor operations (<c>GEMM_TM</c>). <c>SG_TBM</c> / <c>SG_TBN</c> in <c>SHARPLIGHT_GEMM_SG_MACROS</c> fix
    /// one tile (experiments).
    /// </summary>
    private SmallMatrixTile[] SmallMatrixTiles => TensorOpsGemm
        ? [new(64, 128)]
        : DiagnosticSwitches.SmallMatrixGemmExtraMacros.ContainsKey("SG_TBM") || DiagnosticSwitches.SmallMatrixGemmExtraMacros.ContainsKey("SG_TBN")
            ? [new(SmallMatrixTileMacro("SG_TBM", 128), SmallMatrixTileMacro("SG_TBN", 32))]
            : [new(128, 32), new(64, 64)];

    /// <summary>
    /// The tile for <paramref name="rows"/> activation rows: the first of <see cref="SmallMatrixTiles"/> unless the second pads fewer rows
    /// (Llama-3.1-8B gate on the M6: 128 x 32 4.45 TFLOPS at 512 / 2048 rows, but 2.8 against 64 x 64's 3.65 at 160 rows). Both sum
    /// every output in the same order, so the choice changes no bit of the result.
    /// </summary>
    private SmallMatrixTile SmallMatrixTileFor(long rows)
    {
        var tiles = SmallMatrixTiles;
        return tiles.Length == 1 || Grid.Div(rows, tiles[0].Rows) * tiles[0].Rows <= Grid.Div(rows, tiles[1].Rows) * tiles[1].Rows ? tiles[0] : tiles[1];
    }

    /// <summary>
    /// Row counts standing for every launch form of <c>gemm_sg</c> up to <paramref name="rowsMax"/> rows: tile and split depend on the rows
    /// only through their blocks of the smallest tile's rows (every tile's rows are a multiple of it), so the last row count of each block
    /// above the matvecs.
    /// </summary>
    private IEnumerable<long> SmallMatrixProbeRows(long rowsMax)
    {
        long step = SmallMatrixTiles.Min(t => t.Rows);
        for (long rows = step; rows < rowsMax + step; rows += step)
        {
            long probe = Math.Min(rows, rowsMax);
            if (probe > MatvecMaxRows)
            {
                yield return probe;
            }
        }
    }

    /// <summary>K step of a <c>gemm_sg</c> tile.</summary>
    private const long SmallMatrixTileK = 32;

    private static long SmallMatrixTileMacro(string name, long fallback)
        => DiagnosticSwitches.SmallMatrixGemmExtraMacros.TryGetValue(name, out var v) ? long.Parse(v, CultureInfo.InvariantCulture) : fallback;

    /// <summary>Largest K split of <c>gemm_sg</c>, and the K steps each split keeps at least.</summary>
    private const int SmallMatrixMaxSplit = 8;
    private const long SmallMatrixMinSteps = 4;

    private CompiledKernel SmallMatrixKernel(MatMulPlan p, int split, SmallMatrixTile tile)
    {
        var macros = new Dictionary<string, string>(p.Macros) { ["GEMM_SPLITK"] = split.ToString(CultureInfo.InvariantCulture) };
        if (TensorOpsGemm)
        {
            macros["GEMM_TM"] = "1";
        }
        else
        {
            if (!SmallMatrixDoubleBuffer)
            {
                macros["SG_DB"] = "0";
            }

            foreach (var (name, value) in DiagnosticSwitches.SmallMatrixGemmExtraMacros)
            {
                macros[name] = value;
            }

            macros["SG_TBM"] = tile.Rows.ToString(CultureInfo.InvariantCulture);
            macros["SG_TBN"] = tile.Columns.ToString(CultureInfo.InvariantCulture);
        }

        return Lib("matmul.slang", "gemm_sg", macros);
    }

    /// <summary>
    /// True when the simdgroup form of <c>gemm_sg</c> stages through two buffers (<c>SG_DB</c>, one barrier per K step): only on devices
    /// with <see cref="Runtime.DeviceFeatures.MatrixTensorOps"/> (Apple GPU family 10), which run it only with <c>SHARPLIGHT_GEMM_TM=0</c>
    /// and where it is 9-12 % faster (M6, #788). Without tensor operations it is off (#915): on the CI M1 VM the second buffer costs
    /// prefill (Qwen2.5-0.5B Q4_K_M pp512 1380-1394 → 1803-1823 tok/s with <c>SG_DB=0</c>, kernels 1.06-1.17 → 1.42-1.58 TFLOPS at 512
    /// rows; benchmarks §310), and M2-M4 (unmeasured) are assumed to behave like the M1. <c>SG_DB</c> in
    /// <c>SHARPLIGHT_GEMM_SG_MACROS</c> overrides it; outputs are bit-identical either way.
    /// </summary>
    private bool SmallMatrixDoubleBuffer => _opt.Has(Runtime.DeviceFeatures.MatrixTensorOps);

    /// <summary>
    /// True when <c>gemm_sg</c> runs each K step's product as one tensor operation over the staged tiles (<c>GEMM_TM</c>,
    /// <see cref="Runtime.DeviceFeatures.MatrixTensorOps"/>: Metal 4 <c>matmul2d</c> on the matrix units of Apple GPU family 10, ~3x the
    /// simdgroup-matrix products there, #717); <c>SHARPLIGHT_GEMM_TM=0</c> keeps the simdgroup matrices.
    /// </summary>
    private bool TensorOpsGemm => DiagnosticSwitches.TensorOpsGemm && _opt.Has(Runtime.DeviceFeatures.MatrixTensorOps);

    private static Grid SmallMatrixGrid(MatMulPlan p, Bindings b, uint split, SmallMatrixTile tile)
        => new(Grid.Div(p.N, tile.Columns), Grid.Div(p.RowCount(b), tile.Rows), split);

    /// <summary>
    /// K split of <c>gemm_sg</c> for <paramref name="rows"/> activation rows: doubles while the grid is below the device's concurrent
    /// workgroups and every split keeps <see cref="SmallMatrixMinSteps"/> K steps; 1 for rows the matvecs handle.
    /// </summary>
    private int ChooseSmallMatrixSplit(long n, long k, long rows)
    {
        if (rows <= MatvecMaxRows)
        {
            return 1;
        }

        // Workgroups of any tile count alike: the smaller tiles (128 threads) fill the GPU better (4096 x 4096 at 200 rows: 2.1 ms unsplit
        // against 2.3 ms split in two on the M6).
        var tile = SmallMatrixTileFor(rows);
        long tiles = Grid.Div(n, tile.Columns) * Grid.Div(rows, tile.Rows);
        long steps = (k + SmallMatrixTileK - 1) / SmallMatrixTileK;
        int split = 1;
        while (split < SmallMatrixMaxSplit && tiles * split < SimtWorkgroupTarget && steps / (split * 2) >= SmallMatrixMinSteps)
        {
            split *= 2;
        }

        return split;
    }

    /// <summary>
    /// The matvec launch on f32 x, the f16 copy of x for the rows beyond the matvecs (<see cref="QuantizedActivations"/>: shared by the
    /// matmuls reading the same rows, row-ranged under the f16 range guard) and the unsplit <c>gemm_sg</c> reading it, followed by the
    /// undoing of the copy's row scales. Returns the copy and the plan whose macros the split-K launches build on.
    /// </summary>
    private (TensorRef Activations, MatMulPlan Plan) EmitSmallMatrixMatMul(MatMulPlan p)
    {
        if (!p.GemmOnly)
        {
            Emit(MatMulLabel(p), [p.Node], MemberMatvecVariants(p, p.Macros, PlanMatvecVariants(p)),
                [Pointer(p.X), Pointer(p.W), Pointer(p.Y), TokenArg(p.X, p.RowsPerLead)],
                [p.X, p.W], [p.Y]);
        }

        long rowsMax = p.X.Shape[0] * p.RowsPerLead;
        if (rowsMax <= MatvecMaxRows)
        {
            return (p.X, p);
        }

        var half = QuantizedActivations(MatMulLabel(p), [p.Node], p.Node.Inputs[0], p.X, p.XStride, p.RowsPerLead, p.K, MatvecMaxRows + 1, rowsMax,
            ActivationCode.F16);
        var halfPlan = new MatMulPlan
        {
            Node = p.Node,
            X = p.X,
            W = p.W,
            Y = p.Y,
            N = p.N,
            K = p.K,
            XStride = p.XStride,
            RowsPerLead = p.RowsPerLead,
            Macros = WithRangeScales(new Dictionary<string, string>(p.Macros) { ["X_STRIDE"] = p.K.ToString(CultureInfo.InvariantCulture), ["X_F16"] = "1" }, half),
            Coop = false,
            SmallMatrix = true,
            WorkgroupMatrix = false,
            SplitRows = p.SplitRows,
        };
        var tiles = SmallMatrixProbeRows(rowsMax).Where(rows => p.SplitRows(rows) == 1).Select(SmallMatrixTileFor).Distinct().ToList();
        if (tiles.Count == 0)
        {
            tiles.Add(SmallMatrixTiles[0]);
        }

        Emit(MatMulLabel(p), [p.Node],
            [.. tiles.Select(tile => new KernelVariant(b => p.RowCount(b) > MatvecMaxRows && p.Split(b) == 1 && SmallMatrixTileFor(p.RowCount(b)) == tile,
                SmallMatrixKernel(halfPlan, 1, tile), b => SmallMatrixGrid(p, b, 1, tile)))],
            [Pointer(half), Pointer(p.W), Pointer(p.Y), TokenArg(p.X, p.RowsPerLead)],
            [half, p.W], [p.Y]);
        if (_rangeScales.TryGetValue(half, out long scales))
        {
            // The rows of a row-ranged copy that were scaled leave scaled outputs; split-K undoes them in its reduction.
            Emit($"{MatMulLabel(p)} f16 range", [p.Node],
                [new KernelVariant(b => p.RowCount(b) > MatvecMaxRows && p.Split(b) == 1,
                    Lib("data.slang", "f16_range_unscale", Macros(("N", p.N), ("Y_STRIDE", p.Macros["Y_STRIDE"]), ("X_RS", scales + "ull"))),
                    b => new Grid(Grid.Div(p.RowCount(b), 64)))],
                [Pointer(half), Pointer(p.Y), TokenArg(p.X, p.RowsPerLead)],
                [half, p.Y], [p.Y]);
        }

        return (half, halfPlan);
    }

    /// <summary>
    /// Split-K <c>gemm_sg</c> reading <paramref name="activations"/> (the f16 copy of <see cref="EmitSmallMatrixMatMul"/>): partial sums
    /// into the split-K scratch, then <c>splitk_reduce</c>, which also undoes a row-ranged copy's row scales.
    /// </summary>
    private void EmitSmallMatrixSplitKMatMul(MatMulPlan p, TensorRef activations)
    {
        long n = p.N;
        long rowsMax = p.X.Shape[0] * p.RowsPerLead;
        long scratchBytes = 0;
        var splits = new HashSet<(int Split, SmallMatrixTile Tile)>();
        foreach (long probe in SmallMatrixProbeRows(rowsMax))
        {
            int split = p.SplitRows(probe);
            if (split > 1)
            {
                splits.Add((split, SmallMatrixTileFor(probe)));
                scratchBytes = Math.Max(scratchBytes, split * probe * n * 4);
            }
        }

        if (splits.Count == 0)
        {
            return;
        }

        var scratch = SplitScratch(scratchBytes);
        var partial = new TensorRef(scratch, 0, DataType.F32, [scratchBytes / 4], [1], null);
        Emit($"{MatMulLabel(p)} split-k", [p.Node],
            [.. splits.OrderBy(v => v.Split).ThenBy(v => v.Tile.Rows).Select(v => new KernelVariant(
                b => p.RowCount(b) > MatvecMaxRows && p.Split(b) == v.Split && SmallMatrixTileFor(p.RowCount(b)) == v.Tile,
                SmallMatrixKernel(p, v.Split, v.Tile), b => SmallMatrixGrid(p, b, (uint)v.Split, v.Tile)))],
            [Pointer(activations), Pointer(p.W), new PointerArg(scratch, 0), TokenArg(p.X, p.RowsPerLead)],
            [activations, p.W], [partial]);

        // w: unused by the reduction, except that a row-ranged f16 copy (X_RS) goes there for its row scales; the lookup grid of an IQ
        // weight still leads the arguments (the kernel is built for the weight's format).
        bool ranged = p.Macros.ContainsKey("X_RS");
        KernelArg weightArg = Pointer(p.W);
        KernelArg[] reduceArgs = [new PointerArg(scratch, 0), ranged ? Pointer(activations) : weightArg, Pointer(p.Y), TokenArg(p.X, p.RowsPerLead)];
        if (ranged && UsesGrid(p.W.Type))
        {
            reduceArgs = [WithGridArgument([weightArg])[0], .. reduceArgs];
        }

        Emit($"matmul {p.Node.Output.Name} split-k reduce", [p.Node],
            [.. splits.Select(v => v.Split).Distinct().Order().Select(split => new KernelVariant(b => p.RowCount(b) > MatvecMaxRows && p.Split(b) == split,
                Lib("matmul.slang", "splitk_reduce", new Dictionary<string, string>(p.Macros) { ["SPLITK"] = split.ToString(CultureInfo.InvariantCulture) }),
                b => new Grid(Grid.Div(p.RowCount(b) * n, 256))))],
            reduceArgs, ranged ? [partial, activations] : [partial], [p.Y]);
    }
}
