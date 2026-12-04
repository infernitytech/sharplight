using System.Runtime.InteropServices;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Graph.Optimization;

/// <summary>
/// Merges sibling projections: several <c>MatMul</c>s of one x by dense float weights [N, K] of one type and K (an encoder's Q, K and V)
/// become one product over the weights' concatenated rows, followed by a <c>Slice</c> of each member's columns. When each member's only
/// reader is an <c>Add</c> of a bias vector of its width (all constants or all f32 weights [N]), the biases are concatenated as well and
/// the slices take the Adds' place. One wider product keeps more of the machine busy than several narrow ones and reads x once; every
/// output column is still the dot product of the same weight row and the same x row. The merged weight is named after its members joined
/// by '+' and shared by every graph of the process (<see cref="NarrowProductMerging"/>, which merges narrow products of any graph at
/// compile time). It is a view of its members, which stay the definition's weights (adapters rebuild graphs from them): packages store
/// only the members and resolve the merged name when reading (<see cref="NarrowProductMerging.Resolve"/>), as segment workers do.
/// </summary>
/// <remarks>
/// Only for models without states (<see cref="IGraphPass.RequiresStatelessModel"/>): decoders keep their per-layer products, which the GPU
/// lowering groups as multi-output GEMMs and matvecs, and which packages quantize one by one.
/// </remarks>
internal sealed class ProjectionMerge : IGraphPass
{
    /// <inheritdoc/>
    public string Name => GraphPasses.ProjectionMerge;

    /// <inheritdoc/>
    public bool RepeatUntilStable => true;

    /// <inheritdoc/>
    public bool RequiresStatelessModel => true;

    /// <inheritdoc/>
    public ComputeGraph Run(ComputeGraph graph)
    {
        var uses = new ValueUses(graph);
        var groups = new Dictionary<(Value X, DataType Type, long K, string Attributes), List<Node>>();
        foreach (var n in graph.Nodes)
        {
            // A product nobody reads (left behind by an earlier pass of this round) is no projection to merge.
            if (Candidate(n) is not { } key || (uses.Readers(n.Output).Count == 0 && !graph.Outputs.Values.Contains(n.Output)))
            {
                continue;
            }

            if (!groups.TryGetValue(key, out var list))
            {
                groups[key] = list = [];
            }

            list.Add(n);
        }

        var rewriter = new GraphRewriter(graph);
        foreach (var members in groups.Values)
        {
            if (members.Count < 2 || members.Any(m => rewriter.IsGraphOutput(m.Output)))
            {
                continue;
            }

            var weights = members.Select(m => m.Inputs[1].Weight!).ToList();
            if (weights.Any(w => !NarrowProductMerging.SameInputOrder(w, weights[0])))
            {
                continue;
            }

            Merge(members, weights, uses, rewriter);
        }

        return rewriter.Build();
    }

    private static void Merge(List<Node> members, List<WeightInfo> weights, ValueUses uses, GraphRewriter rewriter)
    {
        var first = members[0];
        var x = first.Inputs[0];
        var biases = new List<(Node Add, Value Bias)>(members.Count);
        foreach (var m in members)
        {
            if (uses.SoleReader(m.Output) is { Op.Name: "Add" } add && !rewriter.IsGraphOutput(add.Output) && add.Inputs.Length == 2
                && add.Inputs[add.Inputs[0] == m.Output ? 1 : 0] is var bias && bias != m.Output
                && PatternValues.IsChannelVector(bias, m.Output.Shape[-1].Fixed, m.Output.Rank) && add.Output.Shape.Equals(m.Output.Shape))
            {
                biases.Add((add, bias));
            }
        }

        bool biased = biases.Count == members.Count
                      && (biases.All(b => b.Bias.Kind == ValueKind.Constant) || biases.All(b => b.Bias.Kind == ValueKind.Weight));
        var e = new NodeEmitter(rewriter, first);
        var y = e.Insert(first.Op, first.Attributes, x, rewriter.NewWeight(NarrowProductMerging.MergedWeight(weights)));
        if (biased)
        {
            y = e.Insert(OpRegistry.Get("Add"), Attributes.Empty, y, MergedBias(biases.Select(b => b.Bias).ToList(), rewriter));
        }

        long start = 0;
        for (int i = 0; i < members.Count; i++)
        {
            long rows = weights[i].Shape[0].Fixed;
            var target = biased ? biases[i].Add : members[i];
            if (!rewriter.TryRewrite(target, StandardOps.Slice, Attributes.From(("axis", -1), ("start", start), ("length", rows)), [y]))
            {
                throw new InvalidOperationException($"Merging projections: the slice of {target.Output} does not give its shape.");
            }

            start += rows;
        }
    }

    /// <summary>The biases concatenated: one f32 constant, or one merged weight (<see cref="NarrowProductMerging.MergedWeight"/>).</summary>
    private static Value MergedBias(List<Value> biases, GraphRewriter rewriter)
    {
        string name = string.Join("+", biases.Select(b => b.Name));
        if (biases[0].Kind == ValueKind.Weight)
        {
            return rewriter.NewWeight(NarrowProductMerging.MergedWeight([.. biases.Select(b => b.Weight!)]));
        }

        var bytes = biases.SelectMany(b => b.ConstantData!).ToArray();
        return rewriter.NewConstant(name, DataType.F32, new Shape(MemoryMarshal.Cast<byte, float>(bytes).Length), bytes);
    }

    /// <summary>The group key of a projection (its x, weight type, K and attributes), or null when <paramref name="n"/> is none.</summary>
    private static (Value, DataType, long, string)? Candidate(Node n)
    {
        if (n.Op.Name != "MatMul" || n.Inputs.Length != 2 || n.Writes.Length > 0 || n.Inputs[1] is not { Kind: ValueKind.Weight, Weight: { } w }
            || w.Shape.Rank != 2 || w.Shape[0].IsSymbolic || w.Shape[1].IsSymbolic || w.ScaleRowBlock != 0
            || (w.Type != DataType.F32 && w.Type != DataType.F16 && w.Type != DataType.BF16) || n.Inputs[0].Rank < 2)
        {
            return null;
        }

        string attributes = string.Join(";", n.Attributes.OrderBy(a => a.Key, StringComparer.Ordinal).Select(a => $"{a.Key}={a.Value}"));
        return (n.Inputs[0], w.Type, w.Shape[1].Fixed, attributes);
    }
}
