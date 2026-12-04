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
/// product may pick). The concatenation carries <see cref="ProductsAttribute"/>: the GPU lowering stores the pieces' columns in place
/// (#759).</item>
/// <item><c>Gather</c> (table [V, ...]): one gather per range of table rows with the ids moved into the range and clamped, then the rows of
/// the range each id falls in picked by <c>Where</c>: bit for bit the unsplit rows.</item>
/// <item><c>MatMulId</c> (bank [E, N, K]): by output rows of every expert where pieces [E, rows, K] of at most <see cref="MaxPieces"/> fit
/// (#768): products over the same ids concatenated like <c>MatMul</c>, so each piece computes only its rows of the selected experts and
/// the router's ids stay the products' input (sparse expert compilations take them). Each piece gathers its rows of every expert (a
/// strided copy, not a zero-copy slice). Otherwise by expert ranges (#758): every piece computes every slot (ids outside it clamped onto
/// its first or last expert) and each slot takes the piece its expert is in, bit for bit the unsplit product, at P times the expert
/// arithmetic for P pieces; their ids are computed, so sparse expert compilations do not take them. A bank that needs more than
/// <see cref="MaxPieces"/> pieces of every expert's rows (an expert larger than the limit, many experts) is split in two passes: by as
/// many rows of every expert as one expert's rows fit, then each such piece again, by rows (nested concatenations) or by expert ranges.</item>
/// <item><c>CodebookMatMul</c>: codes and scales by output groups, the codebooks whole in every piece, concatenated like <c>MatMul</c>.</item>
/// <item><c>Conv</c> / <c>SequenceConv2d</c> / <c>Conv1d</c>: weight and bias by output channels, concatenated along the channel axis;
/// grouped ones by whole groups, each piece reading its groups' input channels (a <c>Slice</c>). <c>DeformConv</c> with one group the
/// same way.</item>
/// <item><c>ConvTranspose</c> / <c>ConvTranspose1d</c> (weight [C, O/groups, ...]): grouped ones by whole groups like grouped convolutions;
/// with one group by input channels, the pieces' partial outputs summed (the bias in the first), which sums in another order than the
/// unsplit kernel.</item>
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

    /// <summary>
    /// Attribute of the <c>Concat</c> joining the products of a split <c>MatMul</c> weight (#759): the GPU lowering lets each piece's matvec /
    /// GEMM store its columns in place into the concatenation (row stride the full width), so the concatenation copies nothing.
    /// </summary>
    public const string ProductsAttribute = "split_products";

    /// <summary>The most pieces one weight is split into (the operand limit of <c>Concat</c>); larger splits are left alone.</summary>
    public const int MaxPieces = 64;

    /// <summary>Pieces per source tensor, so every graph and model split from one source shares the pieces (and their device buffers).</summary>
    private static readonly ConditionalWeakTable<IWeightSource, ConcurrentDictionary<(DataType Type, string Shape, int[]? InputOrder, int ScaleRowBlock, ActivationScheme Activations, bool ExpertRows, long First, long Rows), WeightInfo>> s_pieces = [];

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

        var split = SplitOnce(graph, largestBuffer, out bool expertRows);
        // Banks split by rows of every expert whose pieces still exceed the limit (an expert larger than it) are split again.
        return expertRows ? SplitOnce(split, largestBuffer, out _) : split;
    }

    private static ComputeGraph SplitOnce(ComputeGraph graph, long largestBuffer, out bool expertRows)
    {
        expertRows = false;
        var rewriter = new GraphRewriter(graph);
        var values = new Dictionary<(WeightInfo, bool, long, long), Value>();
        var constants = new Dictionary<int, Value>();
        Value Piece(WeightInfo w, long first, long rows) => PieceValue(w, false, first, rows);
        Value PieceValue(WeightInfo w, bool ofEveryExpert, long first, long rows)
        {
            if (!values.TryGetValue((w, ofEveryExpert, first, rows), out var v))
            {
                values[(w, ofEveryExpert, first, rows)] = v = rewriter.NewWeight(PieceOf(w, ofEveryExpert, first, rows));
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
                Concatenate(rewriter, n, w, outputs, -1, products: true);
            }
            else if (n.Op.Name == "Gather" && n.Inputs.Length == 2 && n.Inputs[1].Type == DataType.I32 && n.Inputs[1].Rank == 1
                     && Ranges(n.Inputs[0], largestBuffer) is { } tables)
            {
                indexed.Split(n, 0, 1, tables, gather: true);
            }
            else if (n.Op.Name == "MatMulId" && n.Inputs.Length == 3 && n.Inputs[2].Type == DataType.I32 && n.Inputs[2].Rank == 2
                     && !n.Inputs[2].Shape[1].IsSymbolic && n.Inputs[1].Weight is { Shape.Rank: 3 } bank && bank.ByteSize > largestBuffer)
            {
                // By output rows of every expert where whole-bank pieces fit (#768); else by expert ranges (#758); else, for an expert larger
                // than the limit, by rows of every expert as far as one expert's rows fit (the next pass splits those pieces again).
                var banks = Ranges(n.Inputs[1], largestBuffer);
                var rows = ExpertRowRanges(bank, largestBuffer, wholeBank: true) ?? (banks is null ? ExpertRowRanges(bank, largestBuffer, wholeBank: false) : null);
                if (rows is not null)
                {
                    // The same ids for every piece, outputs concatenated.
                    expertRows |= rows.Count > 0 && PieceOf(bank, true, rows[0].First, rows[0].Rows).ByteSize > largestBuffer;
                    var outputs = rows.Select(r => rewriter.InsertBefore(n, n.Op, n.Attributes, [n.Inputs[0], PieceValue(bank, true, r.First, r.Rows), n.Inputs[2]], n.Group)[0]).ToList();
                    Concatenate(rewriter, n, bank, outputs, -1);
                }
                else if (banks is not null)
                {
                    // Every piece computes every slot with its ids clamped into the piece, and each slot takes the piece its expert falls in.
                    indexed.Split(n, 1, 2, banks, gather: false);
                }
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
            else if (Convolution.Of(n) is { } conv && conv.Ranges(largestBuffer) is { } units)
            {
                conv.Split(rewriter, units, Piece);
            }
        }

        return rewriter.Build();
    }

    private static void Concatenate(GraphRewriter rewriter, Node n, WeightInfo w, List<Value> outputs, int axis, bool products = false)
    {
        var attributes = products ? Attributes.From(("axis", axis), (ProductsAttribute, 1L)) : Attributes.From(("axis", axis));
        if (!rewriter.TryRewrite(n, StandardOps.Concat, attributes, outputs))
        {
            throw new InvalidOperationException($"Splitting {w}: the concatenation of its pieces does not give {n.Output}.");
        }
    }

    /// <summary>
    /// A convolution whose weight can be split: <c>Conv</c>, <c>SequenceConv2d</c>, <c>Conv1d</c> and <c>DeformConv</c> (weight [O, C/g, ...])
    /// by output channels, <c>ConvTranspose</c> / <c>ConvTranspose1d</c> (weight [C, O/g, ...]) by input channels; grouped ones by whole groups.
    /// </summary>
    /// <param name="Node">The convolution.</param>
    /// <param name="InputAxis">The channel axis of its input.</param>
    /// <param name="OutputAxis">The channel axis of its output.</param>
    /// <param name="Groups">Its groups.</param>
    /// <param name="Transposed">Whether the weight's rows are input channels (a transposed convolution).</param>
    /// <param name="BiasInput">The input index of its bias [O], or -1 for none.</param>
    private sealed record Convolution(Node Node, int InputAxis, int OutputAxis, long Groups, bool Transposed, int BiasInput)
    {
        private Value Weight => Node.Inputs[1];

        /// <summary>The splittable convolution <paramref name="n"/> is, or null.</summary>
        public static Convolution? Of(Node n)
        {
            var (inputAxis, outputAxis, transposed) = n.Op.Name switch
            {
                "Conv" or "SequenceConv2d" or "DeformConv" => (1, 1, false),
                "Conv1d" => (1, -1, false),
                "ConvTranspose" => (1, 1, true),
                "ConvTranspose1d" => (1, -1, true),
                _ => (0, 0, false),
            };
            bool deform = n.Op.Name == "DeformConv";
            if (inputAxis == 0 || n.Inputs.Length < 2 || n.Inputs[1].Weight is null || n.Inputs[1].Shape[0].IsSymbolic || (!deform && n.Inputs.Length > 3))
            {
                return null;
            }

            long groups = n.Attributes.Get("groups", 1L);
            int bias = deform ? 3 : n.Inputs.Length > 2 ? 2 : -1;
            // Grouped deformable convolutions tie their offset groups to input channels: left whole.
            if (groups < 1 || (deform && groups != 1) || n.Inputs[1].Shape[0].Fixed % groups != 0)
            {
                return null;
            }

            var w = n.Inputs[1];
            long outputs = transposed ? w.Shape[1].Fixed * groups : w.Shape[0].Fixed;
            if (bias >= 0 && (n.Inputs[bias].Rank != 1 || n.Inputs[bias].Shape[0].IsSymbolic || n.Inputs[bias].Shape[0].Fixed != outputs
                              || (!deform && n.Inputs[bias].Weight is null)))
            {
                return null;
            }

            return new Convolution(n, inputAxis, outputAxis, groups, transposed, bias);
        }

        /// <summary>Weight rows per split unit: a group's rows for grouped convolutions, one row (channel) otherwise.</summary>
        private long UnitRows => Groups > 1 ? Weight.Shape[0].Fixed / Groups : 1;

        /// <summary>The ranges of split units (groups or rows) when the weight exceeds <paramref name="largestBuffer"/>, or null.</summary>
        public List<(long First, long Rows)>? Ranges(long largestBuffer)
        {
            if (Groups == 1)
            {
                return WeightSplitting.Ranges(Weight, largestBuffer);
            }

            var w = Weight.Weight!;
            long rows = w.Shape[0].Fixed;
            return w.ByteSize <= largestBuffer || w.ByteSize % rows != 0 ? null : RowRanges(Groups, w.ByteSize / rows * UnitRows, largestBuffer, 1);
        }

        public void Split(GraphRewriter rewriter, List<(long First, long Rows)> units, Func<WeightInfo, long, long, Value> piece)
        {
            var n = Node;
            var w = Weight.Weight!;
            long unit = UnitRows;
            // Input channels per weight row block: a group's input channels (convolutions: the weight's second axis; transposed: its rows).
            long inputsPerUnit = Groups > 1 ? n.Inputs[0].Shape[InputAxis].Fixed / Groups : 1;
            long outputsPerUnit = Groups > 1 ? (Transposed ? w.Shape[1].Fixed : unit) : 1;
            bool sums = Transposed && Groups == 1;
            var outputs = new List<Value>();
            foreach (var (first, count) in units)
            {
                var inputs = n.Inputs.ToArray();
                inputs[1] = piece(w, first * unit, count * unit);
                if (Groups > 1 || Transposed)
                {
                    inputs[0] = rewriter.InsertBefore(n, StandardOps.Slice, Attributes.From(("axis", InputAxis), ("start", first * inputsPerUnit), ("length", count * inputsPerUnit)),
                        [n.Inputs[0]], n.Group)[0];
                }

                if (BiasInput >= 0)
                {
                    var bias = n.Inputs[BiasInput];
                    if (sums)
                    {
                        // Partial sums over input channels: the first piece adds the bias.
                        if (first != 0)
                        {
                            inputs = inputs[..BiasInput];
                        }
                    }
                    else
                    {
                        inputs[BiasInput] = bias.Weight is { } b
                            ? piece(b, first * outputsPerUnit, count * outputsPerUnit)
                            : rewriter.InsertBefore(n, StandardOps.Slice, Attributes.From(("axis", 0), ("start", first * outputsPerUnit), ("length", count * outputsPerUnit)), [bias], n.Group)[0];
                    }
                }

                var attributes = Groups > 1 ? n.Attributes.With("groups", count) : n.Attributes;
                outputs.Add(rewriter.InsertBefore(n, n.Op, attributes, inputs, n.Group)[0]);
            }

            if (!sums)
            {
                Concatenate(rewriter, n, w, outputs, OutputAxis);
                return;
            }

            var sum = outputs[0];
            for (int i = 1; i < outputs.Count - 1; i++)
            {
                sum = rewriter.InsertBefore(n, OpRegistry.Get("Add"), Attributes.Empty, [sum, outputs[i]], n.Group)[0];
            }

            if (!rewriter.TryRewrite(n, OpRegistry.Get("Add"), Attributes.Empty, [sum, outputs[^1]]))
            {
                throw new InvalidOperationException($"Splitting {w}: the sum of its pieces does not give {n.Output}.");
            }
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

        return RowRanges(total, w.ByteSize / total, largestBuffer, w.ScaleRowBlock > 1 && w.Shape.Rank == 2 ? Lcm(RowAlignment, w.ScaleRowBlock) : RowAlignment);
    }

    /// <summary>
    /// The ranges of output rows (the second axis) an expert bank [E, N, K] larger than <paramref name="largestBuffer"/> bytes is split into,
    /// each taking its rows of every expert (#768): pieces [E, rows, K] that fit the limit with <paramref name="wholeBank"/>, else rows of one
    /// expert that fit it (the pieces then need splitting by experts too). Null when the bank fits or no such split has at most
    /// <see cref="MaxPieces"/> pieces.
    /// </summary>
    internal static List<(long First, long Rows)>? ExpertRowRanges(WeightInfo bank, long largestBuffer, bool wholeBank)
    {
        if (bank.ByteSize <= largestBuffer || bank.Shape.Rank != 3 || bank.Shape[0].IsSymbolic || bank.Shape[1].IsSymbolic || bank.Codebook is not null)
        {
            return null;
        }

        long experts = bank.Shape[0].Fixed, total = bank.Shape[1].Fixed;
        if (total < 2 || bank.ByteSize % (experts * total) != 0 || experts * total > int.MaxValue)
        {
            return null;
        }

        long rowBytes = bank.ByteSize / (experts * total);
        return RowRanges(total, wholeBank ? rowBytes * experts : rowBytes, largestBuffer, bank.ScaleRowBlock > 1 ? Lcm(RowAlignment, bank.ScaleRowBlock) : RowAlignment);
    }

    /// <summary>
    /// Even ranges of <paramref name="total"/> rows of <paramref name="rowBytes"/> bytes that each fit <paramref name="largestBuffer"/>, on
    /// multiples of <paramref name="alignment"/> where that many rows fit; null when not even one row fits or more than
    /// <see cref="MaxPieces"/> would be needed.
    /// </summary>
    private static List<(long First, long Rows)>? RowRanges(long total, long rowBytes, long largestBuffer, long alignment)
    {
        long fit = largestBuffer / rowBytes;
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

    /// <summary>
    /// Resolves the name of a piece (<c>{weight}.rows{first}-{rows}</c>, or <c>{weight}.expertrows{first}-{rows}</c> for rows of every
    /// expert of a bank) against another copy of the model, as a segment worker does for the coordinator's split weights (#1529): the
    /// weight looked up by <paramref name="weights"/> and sliced the way <see cref="Split"/> does (the same instance as the worker's own
    /// splits of it). The weight's name is resolved through <paramref name="weights"/> first and then as a piece itself, so pieces of pieces
    /// (the second pass) resolve too. Null when the name is no piece, the weight is missing or the rows fall outside it.
    /// </summary>
    /// <param name="name">The piece's name.</param>
    /// <param name="weights">Resolves a weight's name, or null.</param>
    public static WeightInfo? Resolve(string name, Func<string, WeightInfo?> weights)
    {
        ArgumentNullException.ThrowIfNull(name);
        ArgumentNullException.ThrowIfNull(weights);
        if (!TryParsePieceName(name, out string weight, out bool ofEveryExpert, out long first, out long rows)
            || (weights(weight) ?? Resolve(weight, weights)) is not { } w)
        {
            return null;
        }

        int axis = ofEveryExpert ? 1 : 0;
        if (w.Shape.Rank <= axis || (ofEveryExpert && w.Shape.Rank != 3) || w.Shape.Dims.Take(axis + 1).Any(d => d.IsSymbolic)
            || first + rows > w.Shape[axis].Fixed)
        {
            return null;
        }

        return PieceOf(w, ofEveryExpert, first, rows);
    }

    /// <summary>The name of a piece of <paramref name="w"/> (parsed back by <see cref="TryParsePieceName"/>).</summary>
    internal static string PieceName(WeightInfo w, bool ofEveryExpert, long first, long rows)
        => $"{w.Name}.{(ofEveryExpert ? ExpertRowsTag : RowsTag)}{first}-{rows}";

    private const string RowsTag = "rows";

    private const string ExpertRowsTag = "expertrows";

    /// <summary>Splits a piece's name (<see cref="PieceName"/>) into its weight's name and its rows.</summary>
    private static bool TryParsePieceName(string name, out string weight, out bool ofEveryExpert, out long first, out long rows)
    {
        weight = "";
        ofEveryExpert = false;
        first = rows = 0;
        int dot = name.LastIndexOf('.');
        int dash = name.LastIndexOf('-');
        if (dot <= 0 || dash < dot)
        {
            return false;
        }

        var tag = name.AsSpan(dot + 1);
        string? kind = tag.StartsWith(ExpertRowsTag, StringComparison.Ordinal) ? ExpertRowsTag
            : tag.StartsWith(RowsTag, StringComparison.Ordinal) ? RowsTag : null;
        if (kind is null
            || !TryParseCount(name.AsSpan(dot + 1 + kind.Length, dash - dot - 1 - kind.Length), out first)
            || !TryParseCount(name.AsSpan(dash + 1), out rows) || rows <= 0)
        {
            return false;
        }

        weight = name[..dot];
        ofEveryExpert = kind == ExpertRowsTag;
        return true;
    }

    /// <summary>A non-negative decimal of digits only (no sign, no white space), as <see cref="PieceName"/> writes it.</summary>
    private static bool TryParseCount(ReadOnlySpan<char> digits, out long value)
    {
        value = 0;
        return digits.Length > 0 && !digits.ContainsAnyExceptInRange('0', '9')
            && long.TryParse(digits, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out value);
    }

    /// <summary>
    /// The row slice of <paramref name="w"/> (with <paramref name="ofEveryExpert"/>: rows [first, first + rows) of every expert of a bank
    /// [E, N, K], gathered into [E, rows, K]), the same instance for every caller splitting the same source the same way. Its name
    /// (<see cref="PieceName"/>) carries the rows, so another copy of the model resolves it (<see cref="Resolve"/>).
    /// </summary>
    private static WeightInfo PieceOf(WeightInfo w, bool ofEveryExpert, long first, long rows)
    {
        var pieces = s_pieces.GetOrCreateValue(w.Source);
        return pieces.GetOrAdd((w.Type, w.Shape.ToString(), w.InputOrder, w.ScaleRowBlock, w.Activations, ofEveryExpert, first, rows), _ =>
        {
            string name = PieceName(w, ofEveryExpert, first, rows);
            if (!ofEveryExpert)
            {
                return w.RowSlice(name, first, rows);
            }

            long experts = w.Shape[0].Fixed, total = w.Shape[1].Fixed;
            var matrices = w.As(w.Name, new Shape(w.Shape.Dims.Skip(2).Prepend(experts * total)));
            var parts = Enumerable.Range(0, (int)experts).Select(e => matrices.RowSlice($"{w.Name}.{e}.rows{first}", e * total + first, rows)).ToList();
            return WeightInfo.Stack(name, parts);
        });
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
