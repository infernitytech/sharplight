using System.Globalization;
using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Products of a split <c>MatMul</c> weight (#747) computed in their column range of the concatenation joining them (#759,
    /// <see cref="PlanSplitProductColumns"/>): their slice is [rows, N] with the concatenation's row stride, which every matvec / GEMM store
    /// takes through <c>Y_STRIDE</c> (<see cref="PlanMatMul"/>).
    /// </summary>
    private readonly HashSet<Value> _columnSlices = [];

    /// <summary>True when <paramref name="concat"/> joins the products of a split <c>MatMul</c> weight (<see cref="WeightSplitting.ProductsAttribute"/>).</summary>
    private static bool IsSplitProducts(Node concat)
        => concat.Op.Name == "Concat" && concat.Attributes.Has(WeightSplitting.ProductsAttribute);

    /// <summary>
    /// The multi-output matvec group of each strided split product (#1885, <see cref="FindSplitProductMatvecGroups"/>): only the matvec forms
    /// (<see cref="EmitMultiMatvec"/>, <see cref="EmitIntDotMultiMatvec"/>), which store each member with its own row stride; none of the
    /// dense-writing GEMM forms of <see cref="_multiGemmOf"/>, so every other launch of a member still stores into its columns.
    /// </summary>
    private readonly Dictionary<Node, MultiGemmGroup> _multiMatvecOf = [];

    /// <summary>The group whose multi-output matvecs serve <paramref name="matmul"/>'s single rows: its <see cref="_multiGemmOf"/> group or its split-product group.</summary>
    private bool TryGetMatvecGroup(Node matmul, [System.Diagnostics.CodeAnalysis.NotNullWhen(true)] out MultiGemmGroup? group)
        => _multiGemmOf.TryGetValue(matmul, out group) || _multiMatvecOf.TryGetValue(matmul, out group);

    /// <summary>
    /// The matmuls producing the inputs of each concatenation of split products (<see cref="IsSplitProducts"/>) that stores them strided
    /// (<see cref="StridedProductColumns"/>), in concatenation order. They stay out of multi-output groups (<see cref="FindMultiGemmGroups"/>),
    /// whose merged GEMM launches write dense outputs, so that they can store into their columns; <see cref="FindSplitProductMatvecGroups"/>
    /// groups them for the matvec forms only. Products whose column slices are contiguous (an LM head's single logits row, #1001) stay in
    /// ordinary groups: the multi-output launch writes each piece's slice in place like any concatenation input.
    /// </summary>
    private List<List<Node>> StridedSplitProducts(List<LoweringUnit> units)
    {
        var products = new List<List<Node>>();
        if (!DiagnosticSwitches.SplitProductsInPlace || _compiler.CompilesCuda(_opt.Target))
        {
            return products;
        }

        var producers = new Dictionary<Value, Node>();
        foreach (var node in units.SelectMany(u => u.Nodes))
        {
            foreach (var output in node.Outputs)
            {
                producers[output] = node;
            }
        }

        foreach (var concat in units.SelectMany(u => u.Nodes).Where(n => IsSplitProducts(n) && StridedProductColumns(n)))
        {
            var pieces = new List<Node>();
            foreach (var input in concat.Inputs)
            {
                if (producers.TryGetValue(input, out var producer) && producer.Op.Name == "MatMul" && !pieces.Contains(producer))
                {
                    pieces.Add(producer);
                }
            }

            products.Add(pieces);
        }

        return products;
    }

    /// <summary>
    /// Groups the strided products of each split weight (<see cref="StridedSplitProducts"/>) for the multi-output matvec (#1885): an LM head
    /// compiled for several logits rows (the multi-sequence decoder, PplBench, speculative verification) still decodes one row per step, and
    /// without a group every piece ran its own <c>matvec_sk</c> (llvmpipe, Qwen3-0.6B f16 head in 3 pieces: ~28-30 ms against one
    /// ~25 ms <c>matvec_sk_multi</c>, benchmarks/1001.md). Plain single-matmul units of one activation tensor, weight format and K, in groups of
    /// up to <see cref="MultiGemmMaxMembers"/> consecutive pieces (the matvec has no column tile, so no width rule). Members are recorded in
    /// <see cref="_multiMatvecOf"/>, which only the matvec launches consult. <c>SHARPLIGHT_SPLIT_PRODUCTS_MULTI_MATVEC=0</c> keeps one launch per piece.
    /// </summary>
    private void FindSplitProductMatvecGroups(List<LoweringUnit> units, List<List<Node>> products)
    {
        if (!DiagnosticSwitches.SplitProductsMultiMatvec || !DiagnosticSwitches.MultiMatvec || products.Count == 0)
        {
            return;
        }

        var plain = new HashSet<Node>(units.Where(u => u.Node is { Op.Name: "MatMul" } && u.Fused is null && u.Absorbed is null && u.Halves is null
                                                      && u.Gathers is null && u.BiasAdd is null).Select(u => u.Node!));
        foreach (var pieces in products)
        {
            var candidates = pieces.Where(m => plain.Contains(m) && !BatchInvariantMatMul(m) && m.Inputs.Length == 2 && m.Inputs[1] is
            {
                Kind: ValueKind.Weight, Shape.Rank: 2
            } w && !w.Shape[0].IsSymbolic && !w.Shape[1].IsSymbolic && WeightFormat(w.Type) is not null).ToList();
            foreach (var kind in candidates.GroupBy(m => (m.Inputs[0], m.Inputs[1].Type, m.Inputs[1].Shape[1].Fixed)))
            {
                foreach (var chunk in kind.Chunk(MultiGemmMaxMembers))
                {
                    if (chunk.Length < 2)
                    {
                        continue;
                    }

                    var group = new MultiGemmGroup { Members = [.. chunk] };
                    foreach (var member in chunk)
                    {
                        _multiMatvecOf[member] = group;
                    }
                }
            }
        }
    }

    /// <summary>
    /// Plans the products of a split <c>MatMul</c> weight (#747: pieces of output rows whose products a <c>Concat</c> marked
    /// <see cref="WeightSplitting.ProductsAttribute"/> joins along the last axis) to store their columns into the concatenation output
    /// in place, row stride the full width, when its slices are strided (more than one row: the contiguous case is planned like any
    /// input). Without it a split LM head cost a copy of its [T, V] f32 output per step. A product qualifies when it is a plain
    /// single-matmul unit of this segment (no epilogue, no multi-output group), f32 like the output, read only by the concatenation, not a
    /// segment output, with K a multiple of 8 or a quantized weight (the weight kernels; the strided bmm fallback is not planned), and its
    /// columns start 256-byte aligned in rows of a multiple of 16 bytes. Not on CUDA compiles (no device there splits weights, and the
    /// hand-written GEMMs store dense rows). The matmul lowering falls back to a dense temporary and a copy of its own for the kernel paths
    /// that do not store through <c>Y_STRIDE</c> (<see cref="ColumnStoresHonoured"/>).
    /// </summary>
    private void PlanSplitProductColumns(Node concat, Dictionary<Value, Node> producers, Dictionary<Value, int> consumers, HashSet<Node> plainMatMuls)
    {
        if (!DiagnosticSwitches.SplitProductsInPlace || _compiler.CompilesCuda(_opt.Target) || !StridedProductColumns(concat))
        {
            return;
        }

        var y = concat.Output;
        long width = y.Shape.Dims[^1].Fixed;

        long start = 0;
        foreach (var input in concat.Inputs)
        {
            long columns = input.Shape.Dims[^1].Fixed;
            long offset = start;
            start += columns;
            if (!producers.TryGetValue(input, out var matmul) || !plainMatMuls.Contains(matmul) || matmul.Inputs.Length != 2
                || input.Type != DataType.F32 || input.Rank != y.Rank || consumers.GetValueOrDefault(input) != 1 || concat.Inputs.Count(i => i == input) != 1
                || _segmentOutputs.Contains(input) || _concatSlices.ContainsKey(input) || _channelsLastParts.ContainsKey(input) || _multiGemmOf.ContainsKey(matmul)
                || offset * 4 % 256 != 0 || columns <= 0)
            {
                continue;
            }

            var weight = matmul.Inputs[1];
            if (weight.Rank != 2 || weight.Shape.Dims[0].IsSymbolic || weight.Shape.Dims[1].IsSymbolic || weight.Shape.Dims[0].Fixed != columns
                || (weight.Shape.Dims[1].Fixed % 8 != 0 && !weight.Type.IsQuantized))
            {
                continue;
            }

            _concatSlices[input] = (y, offset * 4, null);
            _columnSlices.Add(input);
            _concatSliceRoots.Add(y);
        }
    }

    /// <summary>
    /// True when concatenation <paramref name="concat"/> of split products may store them strided (<see cref="PlanSplitProductColumns"/>): it
    /// joins along the last axis, an f32 output of static elements with a static width that is a multiple of 4, and its slices are not
    /// contiguous (more than one row; contiguous slices are planned like any concatenation input).
    /// </summary>
    private bool StridedProductColumns(Node concat)
    {
        var y = concat.Output;
        int axis = concat.Attributes.Get<int>("axis");
        if (axis < 0)
        {
            axis += y.Rank;
        }

        return axis == y.Rank - 1 && y.Rank >= 2 && y.Type == DataType.F32 && StaticElements(y) && !y.Shape.Dims[^1].IsSymbolic
               && y.Shape.Dims[^1].Fixed % 4 == 0 && !HasSlices(y, axis, batchStrided: false);
    }

    /// <summary>
    /// The row stride (elements) <paramref name="y"/>, the output of matmul <paramref name="n"/> over <paramref name="columns"/> output
    /// features, is stored with: the concatenation's width for a product planned in its columns (<see cref="PlanSplitProductColumns"/>), else
    /// <paramref name="columns"/>.
    /// </summary>
    private long OutputRowStride(Node n, TensorRef y, long columns)
        => _columnSlices.Contains(n.Output) && y.Rank >= 2 ? y.Strides[^2] : columns;

    /// <summary>
    /// True when every launch the matmul lowering may emit for <paramref name="plan"/> (a product in its columns) stores through the plan's
    /// <c>Y_STRIDE</c>: the f32 / int-dot matvecs, the few-row MMA, the skinny GEMM, the SIMT GEMM, gemm_cm2 / gemm_nv2 and their split-K
    /// reductions. The int8 / fp8 / fp4 / library GEMMs, the split-f16 and 8x8 subgroup-matrix GEMMs and the fused split-K reduction are
    /// not audited for it: such a product is computed densely and copied into its columns (<see cref="LowerMatMul"/>), the copy the
    /// concatenation made before.
    /// </summary>
    private bool ColumnStoresHonoured(MatMulPlan plan, bool mmq, bool fp8Gemm, bool fp4Gemm, bool library)
        => !mmq && !fp8Gemm && !fp4Gemm && !library && !plan.SplitHalf && !plan.SmallMatrix && !(plan.Coop && FusedSplitKUsable(plan));

    /// <summary>
    /// <paramref name="plan"/> storing into the dense <paramref name="y"/> instead of its columns (<see cref="ColumnStoresHonoured"/>):
    /// its <c>Y_STRIDE</c> back to its own width.
    /// </summary>
    private static MatMulPlan WithDenseOutput(MatMulPlan plan, TensorRef y) => new()
    {
        Node = plan.Node,
        X = plan.X,
        W = plan.W,
        Y = y,
        N = plan.N,
        K = plan.K,
        XStride = plan.XStride,
        RowsPerLead = plan.RowsPerLead,
        Macros = new Dictionary<string, string>(plan.Macros) { ["Y_STRIDE"] = plan.N.ToString(CultureInfo.InvariantCulture) },
        Coop = plan.Coop,
        SplitActivationsOnly = plan.SplitActivationsOnly,
        WeightParts = plan.WeightParts,
        WeightScales = plan.WeightScales,
        SmallMatrix = plan.SmallMatrix,
        WorkgroupMatrix = plan.WorkgroupMatrix,
        GemmOnly = plan.GemmOnly,
        BatchInvariant = plan.BatchInvariant,
        SliceMinRows = plan.SliceMinRows,
        SliceWideMinRows = plan.SliceWideMinRows,
        SliceForcedTileRows = plan.SliceForcedTileRows,
        SplitRows = plan.SplitRows,
    };
}
