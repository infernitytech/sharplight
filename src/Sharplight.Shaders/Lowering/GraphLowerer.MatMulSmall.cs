using System.Globalization;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// Weight matmuls on 8x8 subgroup matrices (<see cref="Runtime.DeviceFeatures.MatrixF16Small"/>, Metal simdgroup_matrix): the
/// <c>gemm_sg</c> tile of 64 tokens x 128 rows, split over K when the grid would leave most of the GPU idle (partials into the split-K
/// scratch, then <c>splitk_reduce</c>). It reads the shared f16 copy of x the tensor-core GEMMs read (row-ranged unless
/// <c>SHARPLIGHT_F16_RANGE=0</c>, so activations beyond f16's range stay finite; #312). With tensor operations
/// (<see cref="Runtime.DeviceFeatures.MatrixTensorOps"/>) the same tile multiplies on Metal 4 <c>matmul2d</c> (<c>GEMM_TM</c>).
/// </summary>
public sealed partial class GraphLowerer
{
    /// <summary>Token rows, output columns and K step of a <c>gemm_sg</c> tile.</summary>
    private const long SmallMatrixTileRows = 64;
    private const long SmallMatrixTileColumns = 128;
    private const long SmallMatrixTileK = 32;

    /// <summary>Largest K split of <c>gemm_sg</c>, and the K steps each split keeps at least.</summary>
    private const int SmallMatrixMaxSplit = 8;
    private const long SmallMatrixMinSteps = 4;

    private CompiledKernel SmallMatrixKernel(MatMulPlan p, int split)
    {
        var macros = new Dictionary<string, string>(p.Macros) { ["GEMM_SPLITK"] = split.ToString(CultureInfo.InvariantCulture) };
        if (TensorOpsGemm)
        {
            macros["GEMM_TM"] = "1";
        }

        return Lib("matmul.slang", "gemm_sg", macros);
    }

    /// <summary>
    /// True when <c>gemm_sg</c> runs each K step's product as one tensor operation over the staged tiles (<c>GEMM_TM</c>,
    /// <see cref="Runtime.DeviceFeatures.MatrixTensorOps"/>: Metal 4 <c>matmul2d</c> on the matrix units of Apple GPU family 10, ~3x the
    /// simdgroup-matrix products there, #717); <c>SHARPLIGHT_GEMM_TM=0</c> keeps the simdgroup matrices.
    /// </summary>
    private bool TensorOpsGemm => DiagnosticSwitches.TensorOpsGemm && _opt.Has(Runtime.DeviceFeatures.MatrixTensorOps);

    private static Grid SmallMatrixGrid(MatMulPlan p, Bindings b, uint split)
        => new(Grid.Div(p.N, SmallMatrixTileColumns), Grid.Div(p.RowCount(b), SmallMatrixTileRows), split);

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

        long tiles = (n + SmallMatrixTileColumns - 1) / SmallMatrixTileColumns * ((rows + SmallMatrixTileRows - 1) / SmallMatrixTileRows);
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
        Emit(MatMulLabel(p), [p.Node],
            [new KernelVariant(b => p.RowCount(b) > MatvecMaxRows && p.Split(b) == 1, SmallMatrixKernel(halfPlan, 1), b => SmallMatrixGrid(p, b, 1))],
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
        var splits = new SortedSet<int>();
        // The split depends on rows only through the tile count: probing every 64 rows covers every split and its largest row count.
        for (long rows = SmallMatrixTileRows; rows < rowsMax + SmallMatrixTileRows; rows += SmallMatrixTileRows)
        {
            long probe = Math.Min(rows, rowsMax);
            int split = p.SplitRows(probe);
            if (probe > MatvecMaxRows && split > 1)
            {
                splits.Add(split);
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
            [.. splits.Select(split => new KernelVariant(b => p.RowCount(b) > MatvecMaxRows && p.Split(b) == split,
                SmallMatrixKernel(p, split), b => SmallMatrixGrid(p, b, (uint)split)))],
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
            [.. splits.Select(split => new KernelVariant(b => p.RowCount(b) > MatvecMaxRows && p.Split(b) == split,
                Lib("matmul.slang", "splitk_reduce", new Dictionary<string, string>(p.Macros) { ["SPLITK"] = split.ToString(CultureInfo.InvariantCulture) }),
                b => new Grid(Grid.Div(p.RowCount(b) * n, 256))))],
            reduceArgs, ranged ? [partial, activations] : [partial], [p.Y]);
    }
}
