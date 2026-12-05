using System.Globalization;
using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Batch-invariant gate / up pairs (#1584, <see cref="Runtime.CompileOptions.BatchInvariant"/>): both products of <paramref name="a"/> and
    /// <paramref name="bNode"/> and their elementwise group in the dual gemm_cm2 forms instead of two gemm_cm2 products (fixed K split S,
    /// <see cref="BatchInvariantMatMul"/>) and the group's own launch. Each product's per-output sum is the single form's: the batches below
    /// <see cref="BatchInvariantDualSliceRows"/> run the split-K dual gemm_cm2 (the same S K slices, the partials of w and w2 as two
    /// [S][T][N] sets) and <c>splitk_reduce_dual</c> (each set summed from zero in slice order, as <c>splitk_reduce</c> does), larger
    /// batches the dual gemm_cm2 with <c>GEMM_SLICES</c> S (the slice totals in registers, as the single form's #1484 slices); unsplit
    /// pairs (S = 1) the dual gemm_cm2 with its staged store (<c>DUAL_STAGED</c>). The row-ranged copy's inverse row scale (<c>X_RS</c>)
    /// is applied to both sums before <c>epi2</c>, the group's expression on the two f32 values, so the output equals the separate
    /// launches' bit for bit (<c>BatchInvariantDualTests</c>). Saves per pair two launches at decode sizes (split-K, two reductions and the
    /// group become one split-K launch and one reduction) and the group's pass over both products. Returns false where it does not apply
    /// (the caller then runs the separate products and the group); <c>SHARPLIGHT_BATCH_INVARIANT_DUAL=0</c> turns it off.
    /// </summary>
    private bool LowerBatchInvariantDualMatMul(Node a, Node bNode, List<Node> group, Value output)
    {
        if (!DiagnosticSwitches.BatchInvariantDualGemm || !DiagnosticSwitches.DualGemm2)
        {
            return false;
        }

        var x = Ref(a.Inputs[0]);
        var weightA = Ref(a.Inputs[1]);
        var weightB = Ref(bNode.Inputs[1]);
        if (weightB.Type != weightA.Type || weightB.Shape[0] != weightA.Shape[0] || weightB.Shape[1] != weightA.Shape[1]
            || weightA.Type == ShaderTypes.MXFP4R)
        {
            return false;
        }

        var planA = PlanMatMul(a, x, weightA, batchInvariant: true);
        var planB = PlanMatMul(bNode, x, weightB, batchInvariant: true);
        int split = planA.SplitRows(1);
        if (!planA.BatchInvariant || !planB.BatchInvariant || planA.WeightParts is not null || planB.WeightParts is not null
            || planA.WeightScales is not null || planB.WeightScales is not null || planB.SplitRows(1) != split
            || planA.RowsPerLead != planB.RowsPerLead || planA.XStride != planB.XStride || planA.Macros.ContainsKey("GEMM_SPLIT"))
        {
            return false;
        }

        EmitWeightPrefetch(a, planA);
        EmitWeightPrefetch(bNode, planB);
        long n = planA.N;
        long k = planA.K;
        long rowsPerLead = planA.RowsPerLead;
        long rowsMax = planA.X.Shape[0] * rowsPerLead;
        var half = SharedHalfActivations(planA, intDot: false, skinny: false, epilogue: false, null)
                   ?? throw new InvalidOperationException("A batch-invariant matmul has an f16 copy of its activations from one row.");
        bool ranged = _rangeScales.ContainsKey(half);
        var y = Produce(output);
        var macros = WithRangeScales(new Dictionary<string, string>(planA.Macros)
        {
            ["X_STRIDE"] = k.ToString(CultureInfo.InvariantCulture),
            ["X_F16"] = "1",
            ["Y_STRIDE"] = n.ToString(CultureInfo.InvariantCulture),
            ["DUAL"] = "1",
        }, half);
        string source = DualEpilogueSource(a, bNode, group, output, "matmul.slang");
        CompiledKernel DualLib(string entry, Dictionary<string, string> entryMacros)
            => _compiler.Compile("matmul_dual.slang", source, entry, _opt.Target,
                new Dictionary<string, string>(entryMacros) { ["KERNEL_" + entry.ToUpperInvariant()] = "1" }, _opt.Cache,
                cancellationToken: _opt.Compile.CancellationToken);
        string groupNames = string.Join(",", group.Select(g => g.Op.Name));
        string label = $"matmul2 {output.Name} [{k}→{n}]x2 {weightA.Type} fused[{groupNames}] invariant";
        Node[] nodes = [a, bNode, .. group];
        var tx = planA.X;
        Func<Bindings, long> rows = b => Rows(b, tx) * rowsPerLead;
        KernelArg[] gemmArgs = [Pointer(half), Pointer(weightA), Pointer(weightB), Pointer(y), TokenArg(tx, rowsPerLead)];
        Grid DualGrid(Bindings b, int tileRows, uint splits = 1) => new(Grid.Div(n, Gemm2Columns(tileRows) / 2), Grid.Div(rows(b), tileRows), splits);

        if (split == 1)
        {
            // No K split at any row count: the dual gemm_cm2 on the single form's tiles, its staged store undoing the row scales.
            var tiles = new SortedSet<int>(new long[] { 1, 33, 49, 65 }.Where(r => r <= rowsMax).Select(r => Gemm2TileRowsFor(r)));
            Emit($"{label} gemm2", nodes,
                [.. tiles.Select(tileRows => new KernelVariant(b => Gemm2TileRowsFor(rows(b)) == tileRows,
                    DualLib("gemm_cm2", new Dictionary<string, string>(Gemm2Macros(macros, tileRows)) { ["DUAL_STAGED"] = "1" }),
                    b => DualGrid(b, tileRows)))],
                gemmArgs, [half, weightA, weightB], [y]);
            return true;
        }

        var (sliceMin, sliceWide) = BatchInvariantDualSliceRows(n, split);
        int SliceTile(long r) => DiagnosticSwitches.BatchInvariantSliceTile ?? (r >= sliceWide ? 48 : 32);
        bool InSlices(long r) => sliceMin > 0 && r >= sliceMin;
        long splitMax = sliceMin > 0 ? Math.Min(rowsMax, sliceMin - 1) : rowsMax;
        if (splitMax >= 1)
        {
            // Decode-sized batches: the split-K dual launch (partials of w, then of w2) and the dual reduction applying the group.
            long scratchBytes = 2L * split * splitMax * n * 4;
            var scratch = SplitScratch(scratchBytes);
            var partial = new TensorRef(scratch, 0, DataType.F32, [scratchBytes / 4], [1], null);
            var splitMacros = new Dictionary<string, string>(macros) { ["SPLITK"] = split.ToString(CultureInfo.InvariantCulture) };
            var tiles = new SortedSet<int>(new long[] { 1, 33, 49, 65 }.Where(r => r <= splitMax).Select(r => Gemm2TileRowsFor(r)));
            Emit($"{label} split-k", nodes,
                [.. tiles.Select(tileRows => new KernelVariant(b => !InSlices(rows(b)) && Gemm2TileRowsFor(rows(b)) == tileRows,
                    DualLib("gemm_cm2", new Dictionary<string, string>(Gemm2Macros(macros, tileRows, split)) { ["SPLITK"] = split.ToString(CultureInfo.InvariantCulture) }),
                    b => DualGrid(b, tileRows, (uint)split)))],
                [Pointer(half), Pointer(weightA), Pointer(weightB), new PointerArg(scratch, 0), TokenArg(tx, rowsPerLead)],
                [half, weightA, weightB], [partial]);
            // w: unused by the reduction, except that a row-ranged copy goes there for its row scales (as for splitk_reduce).
            KernelArg weightArg = Pointer(weightA);
            KernelArg[] reduceArgs = [new PointerArg(scratch, 0), ranged ? Pointer(half) : weightArg, Pointer(weightB), Pointer(y), TokenArg(tx, rowsPerLead)];
            if (ranged && UsesGrid(weightA.Type))
            {
                reduceArgs = [WithGridArgument([weightArg])[0], .. reduceArgs];
            }

            Emit($"{label} split-k reduce", nodes,
                [new KernelVariant(b => !InSlices(rows(b)), DualLib("splitk_reduce_dual", splitMacros), b => new Grid(Grid.Div(rows(b) * n, 256)))],
                reduceArgs, ranged ? [partial, half] : [partial], [y]);
        }

        if (sliceMin > 0 && rowsMax >= sliceMin)
        {
            // Larger batches: the S slices summed in one workgroup, the group in the store.
            var tiles = new SortedSet<int> { SliceTile(sliceMin), SliceTile(rowsMax) };
            Emit($"{label} {split} slices", nodes,
                [.. tiles.Select(tileRows => new KernelVariant(b => InSlices(rows(b)) && SliceTile(rows(b)) == tileRows,
                    DualLib("gemm_cm2", new Dictionary<string, string>(Gemm2Macros(macros, tileRows, split)) { ["GEMM_SLICES"] = split.ToString(CultureInfo.InvariantCulture) }),
                    b => DualGrid(b, tileRows)))],
                gemmArgs, [half, weightA, weightB], [y]);
        }

        return true;
    }

    /// <summary>
    /// First row counts from which a batch-invariant dual pair of <paramref name="n"/> outputs per product with the fixed K split
    /// <paramref name="split"/> sums its K slices inside one workgroup, and from which those take 48-row tiles: the single form's rule
    /// (<see cref="BatchInvariantSliceRows"/>) for the dual grid, whose column tiles hold half as many outputs per product (2 n columns).
    /// Either form gives the same outputs; the rule only picks the faster one.
    /// </summary>
    private (long Min, long Wide) BatchInvariantDualSliceRows(long n, int split)
        => DiagnosticSwitches.GemmBlockK == 64 ? BatchInvariantSliceRows(2 * n, split) : (0, BatchInvariantSliceRows(2 * n, split).Wide);
}
