using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Graph.Optimization;

/// <summary>
/// Splits weights larger than a device's largest weight buffer (<see cref="Runtime.IComputeDevice.LargestWeightBuffer"/>: Vulkan devices
/// without sparse binding, i.e. phones, hold a buffer in one allocation of at most <c>maxMemoryAllocationSize</c>) into row ranges that
/// each fit one buffer (#747). Only the products and lookups whose kernels can take the pieces are rewritten:
/// <list type="bullet">
/// <item><c>MatMul</c> (y = x · Wᵀ, W [N, K]): one product per range of output rows, concatenated along the last axis. Each output
/// column is computed from the same row of W and the same x as before, so the result is the unsplit one (up to a kernel the narrower
/// product may pick).</item>
/// <item><c>Gather</c> (table [V, ...]): one gather per range of table rows with the ids moved into the range and clamped, then the rows of
/// the range each id falls in picked by <c>Where</c>: bit for bit the unsplit rows.</item>
/// <item><c>MatMulId</c> (bank [E, N, K], #758): the same by expert ranges. Every piece computes every slot (ids outside it clamped onto its
/// first or last expert) and each slot takes the piece its expert is in, bit for bit the unsplit product. A piece reads at most the
/// selected experts plus its two edge experts, but its arithmetic covers all slots: P pieces cost P times the expert products' arithmetic.
/// The pieces stay expert-indexed products (<see cref="Runtime.PlacementPlanner"/> groups them with the layer's routed experts while they
/// hold more experts than a row selects); their ids are computed, so sparse expert compilations do not take them.</item>
/// <item><c>CodebookMatMul</c>: codes and scales by output groups, the codebooks whole in every piece, concatenated like <c>MatMul</c>.</item>
/// <item><c>Conv</c> / <c>SequenceConv2d</c> / <c>Conv1d</c> with one group: weight and bias by output channels, concatenated along the
/// channel axis.</item>
/// </list>
/// Rows are contiguous in every storage type, so pieces are zero-copy row slices (<see cref="WeightInfo.RowSlice"/>) and quantized blocks
/// stay whole. Piece boundaries fall on multiples of <see cref="RowAlignment"/> rows where the pieces allow it (repacked layouts group up to
/// 128 rows). Other users of an oversized weight keep it whole (and fail to allocate as before).
/// </summary>
internal static class WeightSplitting
{
    /// <summary>Rows a piece boundary falls on where the limit allows (a multiple of every row grouping the GPU repacks use).</summary>
    public const long RowAlignment = 256;

    /// <summary>Attribute of the piece gathers: the row count of the whole table (for <see cref="TokenEmbeddingRows"/>).</summary>
    public const string TableRowsAttribute = "split_table_rows";

    /// <summary>Attribute of the nodes computing a piece gather's ids from the original ids (for <see cref="TokenEmbeddingRows"/>).</summary>
    public const string PieceIdsAttribute = "split_piece_ids";

    /// <summary>
    /// Attribute of the nodes computing an expert bank piece's ids and slot masks (#758): <see cref="Runtime.PlacementPlanner"/> keeps them
    /// with the layer's routed experts, so the pieces and the selection between them form one expert group.
    /// </summary>
    public const string ExpertIdsAttribute = "split_expert_ids";

    /// <summary>The most pieces one weight is split into (the operand limit of <c>Concat</c>); larger splits are left alone.</summary>
    public const int MaxPieces = 64;

    /// <summary>Pieces per source tensor, so every graph and model split from one source shares the pieces (and their device buffers).</summary>
    private static readonly ConditionalWeakTable<IWeightSource, ConcurrentDictionary<(DataType Type, string Shape, int[]? InputOrder, int ScaleRowBlock, ActivationScheme Activations, long First, long Rows), WeightInfo>> s_pieces = [];

    /// <summary>
    /// The graph with every weight of the nodes listed above larger than <paramref name="largestBuffer"/> bytes split into row ranges, or
    /// <paramref name="graph"/> itself when none is.
    /// </summary>
    public static ComputeGraph Split(ComputeGraph graph, long largestBuffer)
    {
        if (largestBuffer <= 0 || largestBuffer == long.MaxValue)
        {
            return graph;
        }

        var rewriter = new GraphRewriter(graph);
        var values = new Dictionary<(WeightInfo, long, long), Value>();
        var constants = new Dictionary<int, Value>();
        Value Piece(WeightInfo w, long first, long rows)
        {
            if (!values.TryGetValue((w, first, rows), out var v))
            {
                values[(w, first, rows)] = v = rewriter.NewWeight(PieceOf(w, first, rows));
            }

            return v;
        }

        Value Int(int value)
        {
            if (!constants.TryGetValue(value, out var c))
            {
                constants[value] = c = rewriter.NewConstant($"split_i32_{value}", DataType.I32, new Shape(1), BitConverter.GetBytes(value));
            }

            return c;
        }

        // Ids moved into a piece and clamped (shared by the products of one expert-indexed layer, so gate / up keep one ids input), and
        // the masks of the slots at or past a piece's first row.
        var indexed = new IndexedSplit(rewriter, Piece, Int);
        foreach (var n in graph.Nodes)
        {
            if (n.Op.Name == "MatMul" && n.Inputs.Length == 2 && Ranges(n.Inputs[1], largestBuffer) is { } products)
            {
                var w = n.Inputs[1].Weight!;
                var outputs = products.Select(r => rewriter.InsertBefore(n, n.Op, n.Attributes, [n.Inputs[0], Piece(w, r.First, r.Rows)], n.Group)[0]).ToList();
                Concatenate(rewriter, n, w, outputs, -1);
            }
            else if (n.Op.Name == "Gather" && n.Inputs.Length == 2 && n.Inputs[1].Type == DataType.I32 && n.Inputs[1].Rank == 1
                     && Ranges(n.Inputs[0], largestBuffer) is { } tables)
            {
                indexed.Split(n, 0, 1, tables, gather: true);
            }
            else if (n.Op.Name == "MatMulId" && n.Inputs.Length == 3 && n.Inputs[2].Type == DataType.I32 && n.Inputs[2].Rank == 2
                     && !n.Inputs[2].Shape[1].IsSymbolic && Ranges(n.Inputs[1], largestBuffer) is { } banks)
            {
                // Expert banks [E, N, K] by expert ranges (#758): every piece computes every slot with its ids clamped into the piece, and each
                // slot takes the piece its expert falls in.
                indexed.Split(n, 1, 2, banks, gather: false);
            }
            else if (n.Op.Name == "CodebookMatMul" && n.Inputs.Length == 4 && n.Inputs[3].Kind == ValueKind.Weight && n.Inputs[3].Weight is not null
                     && n.Inputs[3].Shape[0] == n.Inputs[1].Shape[0] && Ranges(n.Inputs[1], largestBuffer) is { } groups)
            {
                // Codes [N / OG, K / IG, C] and scales [N / OG, 1, 1, 1] by output groups; every piece reads the codebooks whole.
                var codes = n.Inputs[1].Weight!;
                var scales = n.Inputs[3].Weight!;
                var outputs = groups.Select(r => rewriter.InsertBefore(n, n.Op, n.Attributes,
                    [n.Inputs[0], Piece(codes, r.First, r.Rows), n.Inputs[2], Piece(scales, r.First, r.Rows)], n.Group)[0]).ToList();
                Concatenate(rewriter, n, codes, outputs, -1);
            }
            else if (ConvolutionChannelAxis(n) is { } axis && Ranges(n.Inputs[1], largestBuffer) is { } channels)
            {
                // Convolutions by output channels [O, ...] (one group), the bias with them.
                var w = n.Inputs[1].Weight!;
                var bias = n.Inputs.Length > 2 ? n.Inputs[2].Weight : null;
                var outputs = channels.Select(r => rewriter.InsertBefore(n, n.Op, n.Attributes,
                    bias is null ? [n.Inputs[0], Piece(w, r.First, r.Rows)] : [n.Inputs[0], Piece(w, r.First, r.Rows), Piece(bias, r.First, r.Rows)], n.Group)[0]).ToList();
                Concatenate(rewriter, n, w, outputs, axis);
            }
        }

        return rewriter.Build();
    }

    /// <summary>
    /// The axis of the output channels of a convolution whose weight [O, C, ...] can be split by output channels (one group; a bias, if any,
    /// is a weight [O]); null for every other node.
    /// </summary>
    private static int? ConvolutionChannelAxis(Node n)
    {
        int? axis = n.Op.Name switch
        {
            "Conv" or "SequenceConv2d" => 1,
            "Conv1d" => -1,
            _ => null,
        };
        if (axis is null || n.Inputs.Length is < 2 or > 3 || n.Attributes.Get("groups", 1L) != 1)
        {
            return null;
        }

        var w = n.Inputs[1];
        return n.Inputs.Length == 3 && (n.Inputs[2].Weight is null || n.Inputs[2].Rank != 1 || n.Inputs[2].Shape[0] != w.Shape[0]) ? null : axis;
    }

    private static void Concatenate(GraphRewriter rewriter, Node n, WeightInfo w, List<Value> outputs, int axis)
    {
        if (!rewriter.TryRewrite(n, StandardOps.Concat, Attributes.From(("axis", axis)), outputs))
        {
            throw new InvalidOperationException($"Splitting {w}: the concatenation of its pieces does not give {n.Output}.");
        }
    }

    /// <summary>
    /// Splits a node that reads rows of a weight by ids (<c>Gather</c>: table [V, ...] by ids [T]; <c>MatMulId</c>: bank [E, N, K] by ids
    /// [T, S]): one node per row range with the ids moved into the range and clamped, so every id reads a valid row, then the outputs of the
    /// range each id falls in picked by <c>Where</c> (later ranges override earlier ones). Bit for bit the unsplit outputs.
    /// </summary>
    private sealed class IndexedSplit(GraphRewriter rewriter, Func<WeightInfo, long, long, Value> piece, Func<int, Value> constant)
    {
        private readonly Dictionary<(Value Ids, long First, long Rows), Value> _localIds = [];
        private readonly Dictionary<(Value Ids, long First, int Rank), Value> _masks = [];

        public void Split(Node n, int tableInput, int idsInput, List<(long First, long Rows)> ranges, bool gather)
        {
            var w = n.Inputs[tableInput].Weight!;
            var ids = n.Inputs[idsInput];
            var attributes = gather ? n.Attributes.With(TableRowsAttribute, w.Shape[0].Fixed) : n.Attributes;
            Value? picked = null;
            for (int p = 0; p < ranges.Count; p++)
            {
                var (first, rows) = ranges[p];
                var inputs = n.Inputs.ToArray();
                inputs[tableInput] = piece(w, first, rows);
                inputs[idsInput] = gather ? Local(n, ids, first, rows, true) : SharedLocal(n, ids, first, rows);
                var computed = rewriter.InsertBefore(n, n.Op, attributes, inputs, n.Group)[0];
                if (picked is null)
                {
                    picked = computed;
                    continue;
                }

                var mask = gather ? Mask(n, ids, first, n.Output.Rank, Attributes.Empty) : SharedMask(n, ids, first, n.Output.Rank);
                if (p == ranges.Count - 1)
                {
                    if (!rewriter.TryRewrite(n, StandardOps.Where, Attributes.Empty, [mask, computed, picked]))
                    {
                        throw new InvalidOperationException($"Splitting {w}: the pieces do not give {n.Output}.");
                    }

                    return;
                }

                picked = rewriter.InsertBefore(n, StandardOps.Where, Attributes.Empty, [mask, computed, picked], n.Group)[0];
            }
        }

        /// <summary>The ids moved into the piece [first, first + rows) and clamped to its rows; gathers mark them for <see cref="TokenEmbeddingRows"/>.</summary>
        private Value Local(Node n, Value ids, long first, long rows, bool tokenIds)
        {
            var attributes = Attributes.From((tokenIds ? PieceIdsAttribute : ExpertIdsAttribute, true));
            var local = first == 0 ? ids : rewriter.InsertBefore(n, OpRegistry.Get("Sub"), attributes, [ids, constant((int)first)], n.Group)[0];
            local = rewriter.InsertBefore(n, OpRegistry.Get("Max"), attributes, [local, constant(0)], n.Group)[0];
            return rewriter.InsertBefore(n, OpRegistry.Get("Min"), attributes, [local, constant((int)(rows - 1))], n.Group)[0];
        }

        private Value SharedLocal(Node n, Value ids, long first, long rows)
        {
            if (!_localIds.TryGetValue((ids, first, rows), out var local))
            {
                _localIds[(ids, first, rows)] = local = Local(n, ids, first, rows, tokenIds: false);
            }

            return local;
        }

        /// <summary>Whether each id is at or past <paramref name="first"/>, shaped to broadcast over an output of <paramref name="rank"/>.</summary>
        private Value Mask(Node n, Value ids, long first, int rank, Attributes tag)
        {
            var mask = rewriter.InsertBefore(n, OpRegistry.Get("GreaterEqual"), tag, [ids, constant((int)first)], n.Group)[0];
            if (rank > ids.Rank)
            {
                // 0 keeps a symbolic row count (the ids' other axes are fixed).
                long[] shape = [ids.Shape[0].IsSymbolic ? 0 : ids.Shape[0].Fixed, .. Enumerable.Range(1, ids.Rank - 1).Select(i => ids.Shape[i].Fixed), .. Enumerable.Repeat(1L, rank - ids.Rank)];
                mask = rewriter.InsertBefore(n, StandardOps.Reshape, tag.With("shape", shape), [mask], n.Group)[0];
            }

            return mask;
        }

        private Value SharedMask(Node n, Value ids, long first, int rank)
        {
            if (!_masks.TryGetValue((ids, first, rank), out var mask))
            {
                _masks[(ids, first, rank)] = mask = Mask(n, ids, first, rank, Attributes.From((ExpertIdsAttribute, true)));
            }

            return mask;
        }
    }

    /// <summary>
    /// The row ranges <paramref name="v"/> is split into when it is a weight larger than <paramref name="largestBuffer"/> bytes; null when it
    /// fits, is not a weight, or cannot be split into at most <see cref="MaxPieces"/> pieces of whole rows.
    /// </summary>
    internal static List<(long First, long Rows)>? Ranges(Value v, long largestBuffer)
    {
        if (v.Kind != ValueKind.Weight || v.Weight is not { } w || w.ByteSize <= largestBuffer || w.Shape.Rank == 0 || w.Shape[0].IsSymbolic)
        {
            return null;
        }

        long total = w.Shape[0].Fixed;
        if (total < 2 || w.ByteSize % total != 0 || total > int.MaxValue)
        {
            return null;
        }

        long rowBytes = w.ByteSize / total;
        long fit = largestBuffer / rowBytes;
        long alignment = w.ScaleRowBlock > 1 && w.Shape.Rank == 2 ? Lcm(RowAlignment, w.ScaleRowBlock) : RowAlignment;
        if (fit >= alignment)
        {
            fit -= fit % alignment;
        }
        else
        {
            alignment = 1;
        }

        if (fit < 1)
        {
            return null;
        }

        long count = (total + fit - 1) / fit;
        if (count > MaxPieces)
        {
            return null;
        }

        // Even pieces (rounded up to the alignment, never above what fits): no tiny last piece.
        long rows = Math.Min(fit, ((total + count - 1) / count + alignment - 1) / alignment * alignment);
        var ranges = new List<(long, long)>();
        for (long first = 0; first < total; first += rows)
        {
            ranges.Add((first, Math.Min(rows, total - first)));
        }

        return ranges;
    }

    /// <summary>The row slice of <paramref name="w"/>, the same instance for every caller splitting the same source the same way.</summary>
    private static WeightInfo PieceOf(WeightInfo w, long first, long rows)
    {
        var pieces = s_pieces.GetOrCreateValue(w.Source);
        return pieces.GetOrAdd((w.Type, w.Shape.ToString(), w.InputOrder, w.ScaleRowBlock, w.Activations, first, rows), _ => w.RowSlice($"{w.Name}.rows{first}", first, rows));
    }

    private static long Lcm(long a, long b)
    {
        long x = a, y = b;
        while (y != 0)
        {
            (x, y) = (y, x % y);
        }

        return a / x * b;
    }
}
