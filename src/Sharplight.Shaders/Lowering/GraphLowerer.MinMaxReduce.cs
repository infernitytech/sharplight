using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// A Reduce max and a Reduce min of the same tensor over the same axes as one lowering unit (#1726): DynamicQuantizeLinear's whole-tensor
/// pair (OnnxTranslator.Quant.cs) reads its input once in one split stage (spatial.slang <c>reduce_minmax</c>) and finishes both values in
/// one second launch, instead of two split reductions of two launches each.
/// </summary>
internal sealed partial class GraphLowerer
{
    /// <summary>The first Reduce (graph order) of each max / min pair (<see cref="FoldMinMaxReduces"/>) and its sibling, which its unit absorbs.</summary>
    private readonly Dictionary<Node, Node> _minMaxPairs = [];

    /// <summary>
    /// Pairs single-node Reduce max / min units that read the same value over the same axes: the earlier unit absorbs the later one, so both
    /// are lowered together (<see cref="LowerMinMaxPair"/>). The readers of either output come after both reductions, so the merged unit
    /// at the earlier one's place keeps the order valid.
    /// </summary>
    private void FoldMinMaxReduces(List<LoweringUnit> units, Dictionary<Value, List<Node>> consumers)
    {
        var unitOf = new Dictionary<Node, LoweringUnit>();
        foreach (var unit in units)
        {
            if (PlainReduce(unit) is { } reduce)
            {
                unitOf[reduce] = unit;
            }
        }

        var removed = new HashSet<LoweringUnit>();
        foreach (var unit in units)
        {
            if (removed.Contains(unit) || PlainReduce(unit) is not { } first || MinMaxMode(first) is not { } mode
                || !consumers.TryGetValue(first.Inputs[0], out var readers))
            {
                continue;
            }

            foreach (var other in readers)
            {
                if (other != first && MinMaxMode(other) is { } otherMode && otherMode != mode && other.Inputs[0] == first.Inputs[0]
                    && unitOf.TryGetValue(other, out var otherUnit) && otherUnit != unit && !removed.Contains(otherUnit) && otherUnit.Absorbed is null
                    && SameAxes(first, other))
                {
                    unit.Absorbed = [other];
                    removed.Add(otherUnit);
                    _minMaxPairs[first] = other;
                    break;
                }
            }
        }

        units.RemoveAll(removed.Contains);

        static Node? PlainReduce(LoweringUnit unit)
            => unit is { Node: { Op.Name: "Reduce" } reduce, Fused: null, Absorbed: null, BiasAdd: null, Gathers: null, Halves: null, Dual: null,
                ExpertSum: null, ConvHead: null, MatMulHead: null }
                ? reduce
                : null;

        static string? MinMaxMode(Node n)
            => n.Op.Name == "Reduce" && n.Inputs.Length == 1 && n.Inputs[0].Type == DataType.F32 && n.Attributes.Get("mode", "sum") is "max" or "min"
                ? n.Attributes.Get("mode", "sum")
                : null;

        static bool SameAxes(Node a, Node b)
        {
            int rank = a.Inputs[0].Shape.Rank;
            static SortedSet<long> Norm(Node n, int rank) => [.. n.Attributes.Get<long[]>("axes").Select(ax => ax < 0 ? ax + rank : ax)];
            return Norm(a, rank).SetEquals(Norm(b, rank));
        }
    }

    /// <summary>
    /// Lowers the max / min pair of <paramref name="first"/> and <paramref name="sibling"/> (<see cref="FoldMinMaxReduces"/>): when the
    /// reduction splits (<see cref="ReduceSplit"/>), one <c>reduce_minmax</c> stage reads the input once into max and min partials and a second
    /// one reduces both; otherwise each reduction is lowered on its own.
    /// </summary>
    private void LowerMinMaxPair(Node first, Node sibling)
    {
        var x = AsF32(Ref(first.Inputs[0]), "reduce");
        var (kept, red, rTotal, symReduced, symKept) = ReduceDims(x, first);
        long outputs = Math.Max(1, kept.Aggregate(1L, (acc, k) => acc * k.Shape));
        if (ReduceSplit("max", rTotal, symKept, outputs) is not { } split)
        {
            LowerReduceOne(first);
            LowerReduceOne(sibling);
            return;
        }

        var (maxNode, minNode) = first.Attributes.Get("mode", "sum") == "max" ? (first, sibling) : (sibling, first);
        var yMax = Produce(maxNode.Output);
        var yMin = Produce(minNode.Output);
        var maxPartials = Temp(DataType.F32, [outputs * split], null);
        var minPartials = Temp(DataType.F32, [outputs * split], null);
        var k1 = Lib("spatial.slang", "reduce_minmax", Macros(
            [.. ReduceDimMacros(kept, red, symReduced ? "p.nRed" : rTotal), ("TPO", 256), ("SPLIT", split)]));
        KernelArg reduced = symReduced ? new SymbolArg(x.Symbol!, rTotal / Math.Max(1, x.Shape[0])) : new UIntArg((uint)rTotal);
        Emit($"reduce-minmax-split{split} {maxNode.Output.Name}", [first, sibling], [Always(k1, _ => new Grid((uint)(outputs * split)))],
            [Pointer(x), Pointer(x), Pointer(maxPartials), Pointer(minPartials), new UIntArg((uint)outputs), reduced], [x], [maxPartials, minPartials]);
        var k2 = Lib("spatial.slang", "reduce_minmax", Macros(
            ("KN", 1), ("KSH", outputs), ("KST", split), ("RN", 1), ("RSH", split), ("RST", 1), ("R_TOTAL", split), ("TPO", _opt.SubgroupSize), ("MM_PAIR", 1)));
        long perWg = 256 / _opt.SubgroupSize;
        Emit($"reduce-minmax {maxNode.Output.Name}", [first, sibling], [Always(k2, _ => new Grid(Grid.Div(outputs, perWg)))],
            [Pointer(maxPartials), Pointer(minPartials), Pointer(yMax), Pointer(yMin), new UIntArg((uint)outputs), new UIntArg((uint)split)],
            [maxPartials, minPartials], [yMax, yMin]);
    }
}
