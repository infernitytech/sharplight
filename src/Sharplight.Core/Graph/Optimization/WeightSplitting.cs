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

    /// <summary>The most pieces one weight is split into (the operand limit of <c>Concat</c>); larger splits are left alone.</summary>
    public const int MaxPieces = 64;

    /// <summary>Pieces per source tensor, so every graph and model split from one source shares the pieces (and their device buffers).</summary>
    private static readonly ConditionalWeakTable<IWeightSource, ConcurrentDictionary<(DataType Type, string Shape, int[]? InputOrder, int ScaleRowBlock, ActivationScheme Activations, long First, long Rows), WeightInfo>> s_pieces = [];

    /// <summary>
    /// The graph with every <c>MatMul</c> / <c>Gather</c> weight larger than <paramref name="largestBuffer"/> bytes split into row ranges, or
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

        foreach (var n in graph.Nodes)
        {
            if (n.Op.Name == "MatMul" && n.Inputs.Length == 2 && Ranges(n.Inputs[1], largestBuffer) is { } products)
            {
                var w = n.Inputs[1].Weight!;
                var outputs = products.Select(r => rewriter.InsertBefore(n, n.Op, n.Attributes, [n.Inputs[0], Piece(w, r.First, r.Rows)], n.Group)[0]).ToList();
                if (!rewriter.TryRewrite(n, StandardOps.Concat, Attributes.From(("axis", -1)), outputs))
                {
                    throw new InvalidOperationException($"Splitting {w}: the concatenation of its pieces does not give {n.Output}.");
                }
            }
            else if (n.Op.Name == "Gather" && n.Inputs.Length == 2 && n.Inputs[1].Type == DataType.I32 && n.Inputs[1].Rank == 1
                     && Ranges(n.Inputs[0], largestBuffer) is { } tables)
            {
                SplitGather(rewriter, n, tables, Piece, Int);
            }
        }

        return rewriter.Build();
    }

    private static void SplitGather(GraphRewriter rewriter, Node n, List<(long First, long Rows)> ranges, Func<WeightInfo, long, long, Value> piece, Func<int, Value> constant)
    {
        var w = n.Inputs[0].Weight!;
        var ids = n.Inputs[1];
        var piecesIds = Attributes.From((PieceIdsAttribute, true));
        var gatherAttributes = n.Attributes.With(TableRowsAttribute, w.Shape[0].Fixed);
        int rank = n.Output.Rank;
        Value? picked = null;
        for (int p = 0; p < ranges.Count; p++)
        {
            var (first, rows) = ranges[p];
            // The ids moved into the piece and clamped to its rows: every id reads a valid row; the ones outside are not picked below.
            var local = first == 0 ? ids : rewriter.InsertBefore(n, OpRegistry.Get("Sub"), piecesIds, [ids, constant((int)first)], n.Group)[0];
            local = rewriter.InsertBefore(n, OpRegistry.Get("Max"), piecesIds, [local, constant(0)], n.Group)[0];
            local = rewriter.InsertBefore(n, OpRegistry.Get("Min"), piecesIds, [local, constant((int)(rows - 1))], n.Group)[0];
            var gathered = rewriter.InsertBefore(n, n.Op, gatherAttributes, [piece(w, first, rows), local], n.Group)[0];
            if (picked is null)
            {
                picked = gathered;
                continue;
            }

            // Ids at or past the piece's first row take its rows (later pieces override earlier ones).
            var mask = rewriter.InsertBefore(n, OpRegistry.Get("GreaterEqual"), Attributes.Empty, [ids, constant((int)first)], n.Group)[0];
            if (rank > 1)
            {
                // 0 keeps a symbolic row count.
                long[] shape = [ids.Shape[0].IsSymbolic ? 0 : ids.Shape[0].Fixed, .. Enumerable.Repeat(1L, rank - 1)];
                mask = rewriter.InsertBefore(n, StandardOps.Reshape, Attributes.From(("shape", shape)), [mask], n.Group)[0];
            }

            if (p == ranges.Count - 1)
            {
                if (!rewriter.TryRewrite(n, StandardOps.Where, Attributes.Empty, [mask, gathered, picked]))
                {
                    throw new InvalidOperationException($"Splitting {w}: the gathered pieces do not give {n.Output}.");
                }

                return;
            }

            picked = rewriter.InsertBefore(n, StandardOps.Where, Attributes.Empty, [mask, gathered, picked], n.Group)[0];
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
        long alignment = w.ScaleRowBlock > 1 ? Lcm(RowAlignment, w.ScaleRowBlock) : RowAlignment;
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
