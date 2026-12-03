using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

/// <summary>Softmax-weighted sums: a Softmax, the Mul of its probabilities and the ReduceSum over the softmax axis in one launch (#425).</summary>
internal sealed partial class GraphLowerer
{
    /// <summary>Longest softmax axis a softmax-weighted sum keeps in registers (one thread per output).</summary>
    private const long SoftmaxWeightedSumMaxLength = 32;

    /// <summary>
    /// Reduce nodes that compute a softmax-weighted sum (<see cref="FoldSoftmaxWeightedSums"/>): the Softmax, the Permute that moves its
    /// axis back (or null) and the Mul by the weighted values.
    /// </summary>
    private readonly Dictionary<Node, (Node Softmax, Node? Permute, Node Mul)> _softmaxWeightedSums = [];

    /// <summary>
    /// Finds convex combinations: a ReduceSum over one axis of a Mul whose one factor is a Softmax over that axis (through the Permute
    /// that moves a non-last softmax axis back into place), each value read by the next node only. RAFT's mask upsampling,
    /// sum(softmax(mask, 2) · unfold(flow), 2) on [1, 2, 9, 8, 8, H, W] after every refinement step, ran as a softmax over a densified
    /// copy, a broadcast Mul writing nine products per output and a reduction with a subgroup per 9-value output; the reduce unit
    /// absorbs the three (<see cref="LowerSoftmaxWeightedSum"/>).
    /// </summary>
    private void FoldSoftmaxWeightedSums(List<LoweringUnit> units, Dictionary<Value, List<Node>> consumers)
    {
        var unitOf = new Dictionary<Node, LoweringUnit>();
        foreach (var unit in units)
        {
            foreach (var node in unit.Fused ?? (unit.Node is { } single ? [single] : []))
            {
                unitOf[node] = unit;
            }
        }

        bool Plain(LoweringUnit unit) => unit.Absorbed is null && unit.NormHead is null && unit.NormTail is null && unit.Gathers is null
                                         && unit.MatMulHead is null && unit.ConvHead is null && unit.Dual is null && unit.ExpertSum is null
                                         && unit.BiasAdd is null && unit.Halves is null;
        bool Alone(Node node) => unitOf.TryGetValue(node, out var unit) && (unit.Node == node || unit.Fused is [var only] && only == node) && Plain(unit);
        bool OnlyReader(Value v, Node reader) => !_segmentOutputs.Contains(v) && consumers.TryGetValue(v, out var r) && r.All(c => c == reader);

        var removed = new HashSet<LoweringUnit>();
        foreach (var unit in units)
        {
            if (unit.Node is not { Op.Name: "Reduce" } reduce || !Plain(unit) || reduce.Attributes.Get("mode", "sum") != "sum"
                || reduce.Inputs[0] is not { } summed || summed.Type != DataType.F32 || reduce.Output.Type != DataType.F32
                || reduce.Attributes.Get<long[]>("axes") is not [var axisAttribute]
                || summed.Producer is not { Op.Name: "Mul" } mul || !Alone(mul) || !OnlyReader(summed, reduce))
            {
                continue;
            }

            int rank = summed.Shape.Rank;
            int axis = (int)(axisAttribute < 0 ? axisAttribute + rank : axisAttribute);
            if (axis <= 0 || axis >= rank || summed.Shape[axis].IsSymbolic || summed.Shape[axis].Fixed > SoftmaxWeightedSumMaxLength
                || Enumerable.Range(1, rank - 1).Any(d => summed.Shape[d].IsSymbolic))
            {
                continue;
            }

            foreach (int side in new[] { 0, 1 })
            {
                var probabilities = mul.Inputs[side];
                var weights = mul.Inputs[1 - side];
                if (probabilities.Shape.Rank != rank || weights.Shape.Rank > rank || weights.Type != DataType.F32 || probabilities == weights
                    || !OnlyReader(probabilities, mul) || !probabilities.Shape[axis].Equals(summed.Shape[axis]))
                {
                    continue;
                }

                Node? permute = null;
                var softmaxOutput = probabilities;
                if (probabilities.Producer is { Op.Name: "Permute" } back)
                {
                    var perm = back.Attributes.Get<int[]>("perm");
                    if (perm[axis] != rank - 1 || !unitOf.TryGetValue(back, out var backUnit) || backUnit.Node != back || !OnlyReader(back.Inputs[0], back))
                    {
                        continue;
                    }

                    permute = back;
                    softmaxOutput = back.Inputs[0];
                }
                else if (axis != rank - 1)
                {
                    continue;
                }

                if (softmaxOutput.Producer is not { Op.Name: "Softmax" } softmax || !Alone(softmax) || softmax.Attributes.Get("log", false)
                    || softmax.Inputs[0].Type != DataType.F32 || softmax.Output.Shape.Rank != rank)
                {
                    continue;
                }

                removed.Add(unitOf[softmax]);
                removed.Add(unitOf[mul]);
                if (permute is not null)
                {
                    removed.Add(unitOf[permute]);
                }

                unit.Absorbed = permute is null ? [softmax, mul] : [softmax, permute, mul];
                _softmaxWeightedSums[reduce] = (softmax, permute, mul);
                break;
            }
        }

        units.RemoveAll(removed.Contains);
    }

    /// <summary>Lowers a softmax-weighted sum (<see cref="FoldSoftmaxWeightedSums"/>) as one <c>softmax_wsum</c> launch.</summary>
    private void LowerSoftmaxWeightedSum(Node reduce, (Node Softmax, Node? Permute, Node Mul) parts)
    {
        var (softmax, permute, mul) = parts;
        var logits = AsF32(Ref(softmax.Inputs[0]), "softmax-wsum");
        // The probabilities as the Mul reads them: the softmax input through the Permute (same shape as the softmax output).
        var x = permute is null ? logits : ViewPermute(logits, permute.Attributes.Get<int[]>("perm"));
        var probabilities = permute?.Output ?? softmax.Output;
        var v = AsF32(Ref(mul.Inputs[mul.Inputs[0] == probabilities ? 1 : 0]), "softmax-wsum");
        var y = Produce(reduce.Output);
        var summed = mul.Output;
        int rank = summed.Shape.Rank;
        long axisAttribute = reduce.Attributes.Get<long[]>("axes")[0];
        int axis = (int)(axisAttribute < 0 ? axisAttribute + rank : axisAttribute);
        long[] shape = [.. Enumerable.Range(0, rank).Select(d => d == 0 ? Math.Max(x.Shape[0], v.Rank == rank ? v.Shape[0] : 1) : summed.Shape[d].Fixed)];

        // Right-aligned broadcast strides of the two factors against the Mul's output.
        long StrideOf(TensorRef r, int d)
        {
            int i = r.Rank - rank + d;
            return i >= 0 && r.Shape[i] != 1 ? r.Strides[i] : 0;
        }

        bool symbolic = y.Symbol is not null;
        var dims = new List<(long Shape, long X, long V)>();
        for (int d = 0; d < rank; d++)
        {
            if (d == axis || (shape[d] == 1 && !(d == 0 && symbolic)))
            {
                continue;
            }

            dims.Add((shape[d], StrideOf(x, d), StrideOf(v, d)));
        }

        if (dims.Count == 0)
        {
            dims.Add((1, 0, 0));
        }

        var kernel = Lib("spatial.slang", "softmax_wsum", Macros(("WN", dims.Count), ("WSH", IntList(dims.Select(t => t.Shape))),
            ("WXS", IntList(dims.Select(t => t.X))), ("WVS", IntList(dims.Select(t => t.V))), ("WK", shape[axis]),
            ("WXK", StrideOf(x, axis)), ("WVK", StrideOf(v, axis)), ("SCALE", softmax.Attributes.Get("scale", 1f))));
        long inner = y.Shape.Skip(1).Aggregate(1L, (acc, e) => acc * e);
        var ty = y;
        KernelArg count = symbolic ? new SymbolArg(y.Symbol!, inner) : new UIntArg((uint)y.MaxElements);
        Emit($"softmax-wsum {reduce.Output.Name}", [softmax, .. permute is null ? Array.Empty<Node>() : [permute], mul, reduce],
            [Always(kernel, b => new Grid(Grid.Div(symbolic ? b[ty.Symbol!] * inner : ty.MaxElements, 256)))],
            [Pointer(x), Pointer(v), Pointer(y), count], [x, v], [y]);
    }
}
