using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

// Product input statistics (LoweringOptions.MatMulInputStatistics, llama-imatrix's importance matrix on the GPU providers).
internal sealed partial class GraphLowerer
{
    private readonly List<InputStatisticsBuffer> _inputStatistics = [];
    private readonly HashSet<Node> _statisticsCollected = [];

    /// <summary>
    /// With <see cref="LoweringOptions.MatMulInputStatistics"/>: a launch per product of <paramref name="unit"/> (MatMul / MatMulId of a weight
    /// the collector accepts) that adds its f32 activation rows to the weight's device sums, emitted before the unit's own launches when x
    /// comes from outside the unit (<paramref name="after"/> false), else after them (<paramref name="after"/> true).
    /// </summary>
    private void CollectInputStatistics(LoweringUnit unit, bool after)
    {
        if (_opt.MatMulInputStatistics is not { } statistics)
        {
            return;
        }

        var nodes = unit.Nodes.ToList();
        foreach (var n in nodes)
        {
            if (n.Op.Name is not ("MatMul" or "MatMulId") || n.Inputs.Length < 2 || n.Inputs[1].Kind != ValueKind.Weight
                || _statisticsCollected.Contains(n))
            {
                continue;
            }

            bool inside = n.Inputs[0].Producer is { } producer && nodes.Contains(producer);
            if (inside != after)
            {
                continue;
            }

            _statisticsCollected.Add(n);
            if (!_refs.ContainsKey(n.Inputs[0]) && n.Inputs[0].Kind is ValueKind.Intermediate && inside)
            {
                throw new NotSupportedException($"MatMulInputStatistics: the input of {n.Inputs[1].Name} is fused into its product's launch.");
            }

            EmitInputStatistics(statistics, n);
        }
    }

    private void EmitInputStatistics(MatMulInputStatistics statistics, Node n)
    {
        var weight = n.Inputs[1];
        bool expert = n.Op.Name == "MatMulId";
        int experts = expert ? checked((int)weight.Shape.Dims[0].Fixed) : 1;
        var x = Ref(n.Inputs[0]);
        int k = checked((int)x.Shape[^1]);
        if (statistics.Track(weight.Weight?.Name ?? weight.Name ?? $"value{weight.Id}", experts, k) is not { } entry)
        {
            return;
        }

        if (x.Type != DataType.F32 || !UniformRows(x))
        {
            x = AsDenseF32(x, "input statistics");
        }

        long xStride = x.Rank == 1 ? k : x.Strides[^2];
        var buffer = _inputStatistics.FirstOrDefault(s => s.Entry == entry)?.Buffer;
        if (buffer is null)
        {
            var stats = new InputStatisticsBuffer(NewBuffer(BufferKind.State, "input-stats:" + entry.Weight, 0), entry);
            stats.Buffer.Bytes = stats.Bytes;
            _inputStatistics.Add(stats);
            buffer = stats.Buffer;
        }

        var sums = new TensorRef(buffer, 0, DataType.F32, [buffer.Bytes / 4], [1], null);
        var macros = Macros(("K", k), ("X_STRIDE", xStride), ("MIN_ROWS", statistics.MinRows), ("EXPERTS", expert ? experts : 0),
            ("SLOTS", 1), ("X_PER_SLOT", 0), ("IDS_STRIDE", 1));
        var grid = new Grid(Grid.Div(k, 64));
        if (!expert)
        {
            long inner = 1;
            for (int i = 1; i < x.Rank - 1; i++)
            {
                inner *= x.Shape[i];
            }

            Emit($"input stats {entry.Weight}", [n], [Always(Lib("input_stats.slang", "input_stats", macros), _ => grid)],
                [Pointer(x), Pointer(x), Pointer(sums), TokenArg(x, inner)], [x, sums], [sums]);
            return;
        }

        var ids = Ref(n.Inputs[2]);
        if (ids.Type != DataType.I32 || ids.Rank != 2 || ids.Strides[1] != 1)
        {
            ids = DenseTemp(ids, "input statistics ids");
        }

        long slots = ids.Shape[1];
        bool perSlot = x.Rank == 3;
        if (perSlot && x.Strides[0] != slots * xStride)
        {
            x = DenseTemp(x, "input statistics");
        }

        macros["SLOTS"] = slots.ToString(System.Globalization.CultureInfo.InvariantCulture);
        macros["X_PER_SLOT"] = perSlot ? "1" : "0";
        macros["IDS_STRIDE"] = ids.Strides[0].ToString(System.Globalization.CultureInfo.InvariantCulture);
        Emit($"input stats {entry.Weight}", [n], [Always(Lib("input_stats.slang", "input_stats", macros), _ => grid)],
            [Pointer(x), Pointer(ids), Pointer(sums), TokenArg(ids)], [x, ids, sums], [sums]);
    }

    /// <summary>Whether <paramref name="x"/>'s rows (every dimension but the last) are evenly spaced and its last dimension contiguous.</summary>
    private static bool UniformRows(TensorRef x)
    {
        if (x.Strides[^1] != 1 && x.Shape[^1] != 1)
        {
            return false;
        }

        for (int i = 0; i < x.Rank - 2; i++)
        {
            if (x.Shape[i + 1] != 1 && x.Strides[i] != x.Strides[i + 1] * x.Shape[i + 1])
            {
                return false;
            }
        }

        return true;
    }
}
