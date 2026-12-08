using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>The f16 K / V copies of fused Q / K / V projection outputs by their root value (<see cref="ProducerKvHalfCopy"/>, #1705).</summary>
    private readonly Dictionary<Value, KvHalfCopy> _kvHalfCopies = [];

    /// <summary>
    /// The f16 copy of the K / V columns of <paramref name="value"/>, the dense f32 output <paramref name="y"/> of split-f16 matmul
    /// <paramref name="p"/> (after its fused epilogue, if any), for its gemm_cm2 store and split-K reduction to write (<c>Y_HALF</c>, #1705):
    /// when the matmul takes one scaled f16 product (<c>SPLIT_PARTS</c> 1: fast matrix precision, or reduced precision's scaled products,
    /// where attention takes single f16 products of f32 K / V anyway) on gemm_cm2's staged store (no tensor-operation, 8x8-fragment or
    /// batch-invariant forms; the matvec steps convert their f32 rows, <see cref="EmitKvHalfConversion"/>) and every reader of the value is bidirectional attention reading views of its columns
    /// (<see cref="KvHalfColumn"/>: an encoder's fused Q / K / V projection, ViT / DINOv2). Attention then reads K / V as an f16 cache
    /// (<see cref="KvHalfViews"/>): half the bytes per key tile, stored without conversion (the copy rounds as <c>fe</c>'s own conversion
    /// does, so the scores are bit-identical), and once every reader takes it the store skips the f32 rows of those columns. Null when
    /// not planned; <c>SHARPLIGHT_ATTN_KV_F16_COPY=0</c> disables it. When the query columns start on a 16-column boundary the copy holds
    /// them too (#1720, unless <c>SHARPLIGHT_ATTN_Q_F16_COPY=0</c>): <c>fe</c> then reads the queries from it (<c>Q_F16</c>,
    /// <see cref="QueryHalfPlan"/>), and at the steps where every query reader does the store skips their f32 rows as well, so the
    /// projection stores no f32 rows at all (<see cref="KvHalfCopy.QueryHalfOnly"/>).
    /// </summary>
    private KvHalfCopy? ProducerKvHalfCopy(MatMulPlan p, Value value, TensorRef y)
    {
        if (!DiagnosticSwitches.AttentionKvHalfCopy || !p.SplitHalf || !p.Macros.ContainsKey("SPLIT_PARTS") || p.TensorOpsSplit || p.Frag8
            || p.WorkgroupMatrix || p.BatchInvariant || p.SliceMinRows > 0 || _launchCondition is not null || _opt.MatMulInputStatistics is not null
            || p.Macros.GetValueOrDefault("Y_STRIDE") != p.N.ToString(System.Globalization.CultureInfo.InvariantCulture)
            || DiagnosticSwitches.GemmExtraMacros.Any())
        {
            return null;
        }

        return KvHalfCopyOf(value, y, p.N);
    }

    /// <summary>
    /// The f16 K / V copy of Metal's f16 / bf16-weight Q / K / V projection (#1797): <c>gemm_sg</c>'s tensor-operation store with the bias
    /// group in it (<see cref="EmitSmallMatrixEpilogueGemm"/>) and its <c>splitk_reduce</c> write the K / V columns of the group's output
    /// <paramref name="epilogue"/> as f16 rows (<c>Y_HALF</c>), which <c>fa</c> reads in place (<see cref="StridedFlashTiles"/>); the
    /// other row counts (matvecs, the few-row MMA) convert their f32 rows after the group (<see cref="EmitKvHalfConversion"/>). Planned
    /// before the matmul's launches (outside their row conditions) and kept by node for them; null when not applicable (no reduction in
    /// the last workgroup, <see cref="SmallMatrixSplitKFusedUsable"/>, which does not write the copy).
    /// </summary>
    private KvHalfCopy? SmallMatrixKvHalfCopy(MatMulPlan p, MatMulEpilogueCode epilogue)
    {
        if (!DiagnosticSwitches.AttentionKvHalfCopy || _launchCondition is not null || _opt.MatMulInputStatistics is not null || SmallMatrixSplitKFusedUsable
            || p.X.Shape[0] * p.RowsPerLead <= WideFewRowMmaRows(p) || !StridedKvFlash)
        {
            return null;
        }

        var copy = KvHalfCopyOf(epilogue.OutputValue, epilogue.Output, p.N);
        if (copy is not null)
        {
            _smallMatrixKvCopies[p.Node] = copy;
        }

        return copy;
    }

    /// <summary>The K / V copies of <see cref="SmallMatrixKvHalfCopy"/> by their matmul node.</summary>
    private readonly Dictionary<Node, KvHalfCopy> _smallMatrixKvCopies = [];

    /// <summary>
    /// The f16 copy of the K / V (and, see <see cref="ProducerKvHalfCopy"/>, query) columns of <paramref name="value"/>, whose dense f32
    /// rows of <paramref name="n"/> values in the arena are <paramref name="y"/>, when every reader is bidirectional attention reading
    /// views of its columns (<see cref="KvHalfColumn"/>); registered for the attention readers (<see cref="KvHalfViews"/>), else null.
    /// </summary>
    private KvHalfCopy? KvHalfCopyOf(Value value, TensorRef y, long n)
    {
        if (value.Type != DataType.F32 || y.Type != DataType.F32 || !y.IsDense || y.Buffer != _arena || y.Shape.Length == 0 || y.Shape[^1] != n
            || RootOf(value) != value || _kvHalfCopies.ContainsKey(value) || _segmentOutputs.Contains(value))
        {
            return null;
        }

        if (KvHalfColumn(value, n) is not { } plan)
        {
            return null;
        }

        // The query columns too (#1720), when they start on a fragment boundary of the store (Y_HALF_C0 % 16 == 0).
        bool queries = DiagnosticSwitches.AttentionQueryHalfCopy && DiagnosticSwitches.AttentionEncoderFlash && !SmallFragments && plan.Queries.Count > 0
                       && plan.QueryColumn0 % 16 == 0;
        long column0 = queries ? plan.QueryColumn0 : plan.Column0;
        long rows = y.Shape.Aggregate(1L, (a, d) => a * d) / n;
        var allocation = new object();
        long offset = _alloc.Allocate(allocation, rows * (n - column0) * 2);
        if (!_rootScratch.TryGetValue(value, out var list))
        {
            _rootScratch[value] = list = [];
        }

        list.Add(allocation);
        long[] shape = [.. y.Shape[..^1], n - column0];
        var copy = new KvHalfCopy
        {
            Y = y,
            Copy = new TensorRef(_arena, offset, DataType.F16, shape, TensorRef.DenseStrides(shape), y.Symbol),
            Columns = n,
            Column0 = column0,
            KvColumn0 = plan.Column0,
            Expected = plan.Readers,
            ExpectedQueries = queries ? plan.Queries : [],
        };
        _kvHalfCopies[value] = copy;
        _deferredCopyChecks.Add(copy.Settle);
        return copy;
    }

    /// <summary>
    /// The launch converting the f32 columns of <paramref name="copy"/>'s projection rows (K / V, and the queries when the copy holds them:
    /// <c>fe</c> runs from <c>SplitMaxRows</c> + 1 rows) into the copy at the steps where <paramref name="when"/> holds: those of the matvecs
    /// (up to <c>MatvecMaxRows</c> rows), which store f32 rows only.
    /// </summary>
    private void EmitKvHalfConversion(KvHalfCopy copy, IEnumerable<Node> nodes, Func<Bindings, bool> when)
    {
        var y = copy.Y;
        var src = new TensorRef(y.Buffer, y.ByteOffset + (4 * copy.Column0), DataType.F32, copy.Copy.Shape, y.Strides, y.Symbol);
        var dst = copy.Copy;
        var outer = _launchCondition;
        _launchCondition = b => (outer?.Invoke(b) ?? true) && when(b);
        EmitGen($"matmul {nodes.First().Output.Name} →f16 k/v rows", nodes, dst.Shape, dst.Symbol, [src], [dst],
            $"  p.out0[idx] = {FromFloat(DataType.F16, $"p.in0[{BroadcastLin(src, dst.Shape)}]")};");
        _launchCondition = outer;
    }

    /// <summary>
    /// The first column of the K / V rows of <paramref name="value"/> (rows of <paramref name="n"/> values) and the attention inputs
    /// reading them, when every reader of the value is an <c>Attention</c> node reading it as q, k or v through views (a <c>Slice</c> of
    /// its last axis followed by reshapes, as ProjectionMerge leaves them) and every query view lies before every key and value view;
    /// else null. Also the first query column and the attentions reading their queries from the value (#1720). A prediction from the
    /// graph: <see cref="KvHalfViews"/> and <see cref="QueryHalfPlan"/> check the lowered views.
    /// </summary>
    private (long Column0, HashSet<(Node Node, int Input)> Readers, long QueryColumn0, HashSet<Node> Queries)? KvHalfColumn(Value value, long n)
    {
        var producers = new Dictionary<Value, Node>();
        foreach (var node in _seg.Nodes)
        {
            foreach (var output in node.Outputs)
            {
                producers[output] = node;
            }
        }

        long column0 = long.MaxValue, queryEnd = 0, queryStart = long.MaxValue;
        var readers = new HashSet<(Node, int)>();
        var queries = new HashSet<Node>();
        foreach (var node in _seg.Nodes)
        {
            for (int i = 0; i < node.Inputs.Length; i++)
            {
                var input = node.Inputs[i];
                if (RootOf(input) != value)
                {
                    continue;
                }

                if (node.Op.Category == OpCategory.View)
                {
                    if (_segmentOutputs.Contains(node.Output))
                    {
                        return null;
                    }

                    continue;
                }

                if (node.Op.Name != "Attention" || i > 2 || ViewColumns(input, value, n, producers) is not { } columns)
                {
                    return null;
                }

                if (i == 0)
                {
                    queryEnd = Math.Max(queryEnd, columns.End);
                    queryStart = Math.Min(queryStart, columns.Start);
                    queries.Add(node);
                }
                else
                {
                    column0 = Math.Min(column0, columns.Start);
                    readers.Add((node, i));
                }
            }
        }

        return readers.Count > 0 && queryEnd <= column0 && column0 % 16 == 0 && n % 8 == 0 ? (column0, readers, queryStart, queries) : null;
    }

    /// <summary>
    /// The columns [Start, End) of <paramref name="root"/>'s rows (<paramref name="n"/> values) that view <paramref name="v"/> covers:
    /// reshapes over at most one <c>Slice</c> of the root's last axis (all columns without one); null for other views.
    /// </summary>
    private static (long Start, long End)? ViewColumns(Value v, Value root, long n, Dictionary<Value, Node> producers)
    {
        while (v != root)
        {
            if (!producers.TryGetValue(v, out var node) || node.Op.Category != OpCategory.View)
            {
                return null;
            }

            if (node.Op.Name == "Slice")
            {
                int rank = node.Inputs[0].Shape.Rank;
                int axis = node.Attributes.Get<int>("axis");
                if (node.Inputs[0] != root || (axis < 0 ? axis + rank : axis) != rank - 1)
                {
                    return null;
                }

                long start = node.Attributes.Get<long>("start");
                return (start, start + node.Attributes.Get<long>("length"));
            }

            if (node.Op.Name != "Reshape")
            {
                return null;
            }

            v = node.Inputs[0];
        }

        return (0, n);
    }

    /// <summary>
    /// K / V of bidirectional attention node <paramref name="n"/> as views of the f16 copies of their projection's K / V columns
    /// (<see cref="ProducerKvHalfCopy"/>: one copy of a fused projection; <see cref="SlicedMemberKvHalfCopy"/>: one per column member,
    /// #1940), when <paramref name="k"/> and <paramref name="v"/> are [T, H, D] views of rows of those projections' outputs lying in
    /// the copies' columns; else the inputs unchanged. Marks the copies taken by them, or failed when a reader would need the f32 rows
    /// of their columns (the store then keeps them).
    /// </summary>
    private (TensorRef K, TensorRef V) KvHalfViews(Node n, TensorRef q, TensorRef k, TensorRef v)
    {
        _kvHalfCopies.TryGetValue(RootOf(n.Inputs[1]), out var kc);
        _kvHalfCopies.TryGetValue(RootOf(n.Inputs[2]), out var vc);
        var kh = kc is null ? null : KvHalfView(n, q, k, kc);
        var vh = vc is null ? null : KvHalfView(n, q, v, vc);
        if (kh is null || vh is null)
        {
            kc?.Failed = true;
            vc?.Failed = true;
            return (k, v);
        }

        kc!.Taken.Add((n, 1));
        vc!.Taken.Add((n, 2));
        return (kh, vh);
    }

    /// <summary>
    /// The f16 view of <paramref name="copy"/> holding K / V input <paramref name="t"/> of attention <paramref name="n"/> (<see cref="CopyView"/>
    /// from the copy's first K / V column), else null; also null when the queries <paramref name="q"/> come from the same projection
    /// but do not lie before its K / V columns (the f32 rows there may be skipped; those of the queries only where <c>fe</c> reads them
    /// from the copy, <see cref="QueryHalfPlan"/>).
    /// </summary>
    private TensorRef? KvHalfView(Node n, TensorRef q, TensorRef t, KvHalfCopy copy)
    {
        bool queryOk = !_kvHalfCopies.TryGetValue(RootOf(n.Inputs[0]), out var qc) || qc != copy
                       || CopyColumns(q, copy) is { } columns && columns.End <= copy.KvColumn0;
        return queryOk ? CopyView(t, copy, copy.KvColumn0) : null;
    }

    /// <summary>
    /// The columns [Start, End) of <paramref name="copy"/>'s projection rows that the [T, H, D] f32 view <paramref name="t"/> reads (row
    /// stride the projection's, unit element stride, starting in its first row), else null.
    /// </summary>
    private static (long Start, long End)? CopyColumns(TensorRef t, KvHalfCopy copy)
    {
        var y = copy.Y;
        long elements = y.Shape.Aggregate(1L, (a, d) => a * d);
        long offset = t.ByteOffset - y.ByteOffset;
        if (t.Buffer != y.Buffer || t.Type != DataType.F32 || t.Rank != 3 || t.Strides[2] != 1 || t.Strides[0] != copy.Columns
            || offset < 0 || offset % 4 != 0 || offset / 4 >= copy.Columns || t.Shape[0] * copy.Columns != elements)
        {
            return null;
        }

        long start = offset / 4;
        long end = start + ((t.Shape[1] - 1) * t.Strides[1]) + t.Shape[2];
        return end <= copy.Columns ? (start, end) : null;
    }

    /// <summary>The f16 view of the copy holding the values of f32 view <paramref name="t"/> (<see cref="CopyColumns"/> from <paramref name="column0"/>, at least the copy's first column), else null.</summary>
    private static TensorRef? CopyView(TensorRef t, KvHalfCopy copy, long column0)
    {
        if (CopyColumns(t, copy) is not { } columns || columns.Start < Math.Max(column0, copy.Column0))
        {
            return null;
        }

        var c = copy.Copy;
        return new TensorRef(c.Buffer, c.ByteOffset + (2 * (columns.Start - copy.Column0)), DataType.F16, t.Shape,
            [copy.Columns - copy.Column0, t.Strides[1], 1], t.Symbol);
    }
}
