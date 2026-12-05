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
    /// not planned; <c>SHARPLIGHT_ATTN_KV_F16_COPY=0</c> disables it.
    /// </summary>
    private KvHalfCopy? ProducerKvHalfCopy(MatMulPlan p, Value value, TensorRef y)
    {
        if (!DiagnosticSwitches.AttentionKvHalfCopy || !p.SplitHalf || !p.Macros.ContainsKey("SPLIT_PARTS") || p.TensorOpsSplit || p.Frag8
            || p.WorkgroupMatrix || p.BatchInvariant || p.SliceMinRows > 0 || _launchCondition is not null || _opt.MatMulInputStatistics is not null
            || value.Type != DataType.F32 || y.Type != DataType.F32 || !y.IsDense || y.Buffer != _arena || y.Shape.Length == 0 || y.Shape[^1] != p.N
            || RootOf(value) != value || _kvHalfCopies.ContainsKey(value) || _segmentOutputs.Contains(value)
            || p.Macros.GetValueOrDefault("Y_STRIDE") != p.N.ToString(System.Globalization.CultureInfo.InvariantCulture)
            || DiagnosticSwitches.GemmExtraMacros.Any())
        {
            return null;
        }

        if (KvHalfColumn(value, p.N) is not { } plan)
        {
            return null;
        }

        long rows = y.Shape.Aggregate(1L, (a, d) => a * d) / p.N;
        var allocation = new object();
        long offset = _alloc.Allocate(allocation, rows * (p.N - plan.Column0) * 2);
        if (!_rootScratch.TryGetValue(value, out var list))
        {
            _rootScratch[value] = list = [];
        }

        list.Add(allocation);
        long[] shape = [.. y.Shape[..^1], p.N - plan.Column0];
        var copy = new KvHalfCopy
        {
            Y = y,
            Copy = new TensorRef(_arena, offset, DataType.F16, shape, TensorRef.DenseStrides(shape), y.Symbol),
            Columns = p.N,
            Column0 = plan.Column0,
            Expected = plan.Readers,
        };
        _kvHalfCopies[value] = copy;
        _deferredCopyChecks.Add(copy.Settle);
        return copy;
    }

    /// <summary>
    /// The launch converting the f32 K / V columns of <paramref name="copy"/>'s projection rows into the copy at the steps where
    /// <paramref name="when"/> holds: those of the matvecs (up to <c>MatvecMaxRows</c> rows), which store f32 rows only.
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
    /// else null. A prediction from the graph: <see cref="KvHalfViews"/> checks the lowered views.
    /// </summary>
    private (long Column0, HashSet<(Node Node, int Input)> Readers)? KvHalfColumn(Value value, long n)
    {
        var producers = new Dictionary<Value, Node>();
        foreach (var node in _seg.Nodes)
        {
            foreach (var output in node.Outputs)
            {
                producers[output] = node;
            }
        }

        long column0 = long.MaxValue, queryEnd = 0;
        var readers = new HashSet<(Node, int)>();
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
                }
                else
                {
                    column0 = Math.Min(column0, columns.Start);
                    readers.Add((node, i));
                }
            }
        }

        return readers.Count > 0 && queryEnd <= column0 && column0 % 16 == 0 && n % 8 == 0 ? (column0, readers) : null;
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
    /// K / V of bidirectional attention node <paramref name="n"/> as views of the f16 copy of their projection's K / V columns
    /// (<see cref="ProducerKvHalfCopy"/>), when <paramref name="k"/> and <paramref name="v"/> are [T, H, D] views of rows of that
    /// projection's output lying in the copy's columns; else the inputs unchanged. Marks the copy taken by them, or failed when a reader
    /// would need the f32 rows of its columns (the store then keeps them).
    /// </summary>
    private (TensorRef K, TensorRef V) KvHalfViews(Node n, TensorRef q, TensorRef k, TensorRef v)
    {
        var root = RootOf(n.Inputs[1]);
        if (!_kvHalfCopies.TryGetValue(root, out var copy) || RootOf(n.Inputs[2]) != root)
        {
            foreach (int i in (int[])[1, 2])
            {
                if (_kvHalfCopies.TryGetValue(RootOf(n.Inputs[i]), out var other))
                {
                    other.Failed = true;
                }
            }

            return (k, v);
        }

        // The query rows must lie before the copy's columns (the f32 rows there may be skipped).
        bool queryOk = RootOf(n.Inputs[0]) != root || CopyColumns(q, copy) is { } qc && qc.End <= copy.Column0;
        var kh = CopyView(k, copy);
        var vh = CopyView(v, copy);
        if (!queryOk || kh is null || vh is null)
        {
            copy.Failed = true;
            return (k, v);
        }

        copy.Taken.Add((n, 1));
        copy.Taken.Add((n, 2));
        return (kh, vh);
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

    /// <summary>The f16 view of the copy holding the values of f32 view <paramref name="t"/> (<see cref="CopyColumns"/> within the copy's columns), else null.</summary>
    private static TensorRef? CopyView(TensorRef t, KvHalfCopy copy)
    {
        if (CopyColumns(t, copy) is not { } columns || columns.Start < copy.Column0)
        {
            return null;
        }

        var c = copy.Copy;
        return new TensorRef(c.Buffer, c.ByteOffset + (2 * (columns.Start - copy.Column0)), DataType.F16, t.Shape,
            [copy.Columns - copy.Column0, t.Strides[1], 1], t.Symbol);
    }
}
