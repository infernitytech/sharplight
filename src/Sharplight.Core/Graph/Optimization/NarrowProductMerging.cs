using System.Runtime.CompilerServices;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Graph.Optimization;

/// <summary>
/// Merges narrow sibling products (#1214): <c>MatMul</c>s that read the same x with 16- or 32-bit float weights [N, K] of one type and
/// K, each narrower than <see cref="MaxRows"/> output rows, become one product over the weights' concatenated rows, followed by a
/// <c>Slice</c> of each member's columns. A gated DeltaNet layer's β and α projections ([hidden → heads] each) are two such products:
/// at a 2,048-row prompt step on the GPU each was a split-K GEMM of its own with a reduction, which the merged product halves. Every
/// output column is still the dot product of the same weight row and the same x row; the GPU kernels may pick another K split for the
/// wider product (rounding as between any two split counts). Wider products keep their own launches (the GPU's multi-output GEMMs group
/// q / k / v-like siblings whose widths are multiples of the column tile), and so do the pieces of a split weight (products joined by a
/// <c>Concat</c> marked <see cref="WeightSplitting.ProductsAttribute"/>, #1889). Off with <c>SHARPLIGHT_MERGE_NARROW_PRODUCTS=0</c>.
/// </summary>
internal static class NarrowProductMerging
{
    /// <summary>Products with at least this many output rows (the GPU GEMMs' 128-column tile) are not merged.</summary>
    public const long MaxRows = 128;

    /// <summary>Whether the merge runs (<c>SHARPLIGHT_MERGE_NARROW_PRODUCTS</c>, default on).</summary>
    public static bool Enabled => FeatureToggles.ReadBool("SHARPLIGHT_MERGE_NARROW_PRODUCTS") ?? true;

    /// <summary>The merged weights per first member's source, so every graph compiled from one model shares them (and their device buffers).</summary>
    private static readonly ConditionalWeakTable<IWeightSource, MergedWeights> s_merged = [];

    /// <summary>
    /// The graph with every group of narrow sibling products merged, or <paramref name="graph"/> itself when there is none (or the merge is
    /// off).
    /// </summary>
    public static ComputeGraph Merge(ComputeGraph graph)
    {
        if (!Enabled)
        {
            return graph;
        }

        // The pieces of a split weight (#747) stay apart: merging them gives back the weight placement splits again, and the in-place
        // column stores of their concatenation (#759) would become a Slice → Concat copy (#1889).
        var splitPieces = graph.Nodes.Where(m => m.Op.Name == "Concat" && m.Attributes.Has(WeightSplitting.ProductsAttribute))
            .SelectMany(m => m.Inputs).ToHashSet();
        var groups = new Dictionary<(Value X, DataType Type, long K, string Attributes), List<Node>>();
        foreach (var n in graph.Nodes)
        {
            if (Candidate(n) is { } key && !splitPieces.Contains(n.Output))
            {
                if (!groups.TryGetValue(key, out var list))
                {
                    groups[key] = list = [];
                }

                list.Add(n);
            }
        }

        var rewriter = new GraphRewriter(graph);
        foreach (var members in groups.Values)
        {
            if (members.Count < 2 || members.Any(m => rewriter.IsGraphOutput(m.Output)))
            {
                continue;
            }

            var first = members[0];
            var weights = members.Select(m => m.Inputs[1].Weight!).ToList();
            if (weights.Any(w => !SameInputOrder(w, weights[0])))
            {
                continue;
            }

            var merged = rewriter.NewWeight(MergedWeight(weights));
            var product = rewriter.InsertBefore(first, first.Op, first.Attributes, [first.Inputs[0], merged], first.Group)[0];
            long start = 0;
            foreach (var m in members)
            {
                long rows = m.Inputs[1].Shape[0].Fixed;
                if (!rewriter.TryRewrite(m, StandardOps.Slice, Attributes.From(("axis", -1), ("start", start), ("length", rows)), [product]))
                {
                    throw new InvalidOperationException($"Merging narrow products: the slice of {m.Output} does not give its shape.");
                }

                start += rows;
            }
        }

        return rewriter.Build();
    }

    /// <summary>
    /// Resolves the name of a merged weight (its members' names joined by '+') against another copy of the model, as a segment worker does
    /// for the coordinator's merged products (#1524) and a package reader for the merged projections and biases of
    /// <see cref="ProjectionMerge"/> (#1526, stored as their members only): the members looked up by <paramref name="weights"/> and
    /// concatenated by rows the way <see cref="MergedWeight"/> does (and shared with the process's own merges). Null when the name is no merge
    /// or a member is missing or does not fit the others.
    /// </summary>
    /// <param name="name">The merged weight's name.</param>
    /// <param name="weights">Resolves a member's name, or null.</param>
    public static WeightInfo? Resolve(string name, Func<string, WeightInfo?> weights)
    {
        ArgumentNullException.ThrowIfNull(name);
        ArgumentNullException.ThrowIfNull(weights);
        var names = name.Split('+');
        if (names.Length < 2)
        {
            return null;
        }

        var members = new List<WeightInfo>(names.Length);
        foreach (string member in names)
        {
            if (member.Length == 0 || weights(member) is not { } w || w.Shape.Rank is not (1 or 2) || w.Shape.Dims.Any(d => d.IsSymbolic))
            {
                return null;
            }

            members.Add(w);
        }

        if (members.Any(w => w.Type != members[0].Type || w.Shape.Rank != members[0].Shape.Rank || !w.Shape.Dims[1..].SequenceEqual(members[0].Shape.Dims[1..])
                             || !SameInputOrder(w, members[0])))
        {
            return null;
        }

        return MergedWeight(members);
    }

    /// <summary>The group key of a narrow product (its x, weight type, K and attributes), or null when <paramref name="n"/> is none.</summary>
    private static (Value, DataType, long, string)? Candidate(Node n)
    {
        if (n.Op.Name != "MatMul" || n.Inputs.Length != 2 || n.Writes.Length > 0 || n.Inputs[1] is not { Kind: ValueKind.Weight, Weight: { } w }
            || w.Shape.Rank != 2 || w.Shape[0].IsSymbolic || w.Shape[1].IsSymbolic || w.Shape[0].Fixed >= MaxRows || w.ScaleRowBlock != 0
            || (w.Type != DataType.F32 && w.Type != DataType.F16 && w.Type != DataType.BF16) || n.Inputs[0].Rank < 2)
        {
            return null;
        }

        string attributes = string.Join(";", n.Attributes.OrderBy(a => a.Key, StringComparer.Ordinal).Select(a => $"{a.Key}={a.Value}"));
        return (n.Inputs[0], w.Type, w.Shape[1].Fixed, attributes);
    }

    /// <summary>Whether two weights read their input in the same order (<see cref="WeightInfo.InputOrder"/>).</summary>
    internal static bool SameInputOrder(WeightInfo a, WeightInfo b)
        => ReferenceEquals(a.InputOrder, b.InputOrder) || (a.InputOrder is not null && b.InputOrder is not null && a.InputOrder.AsSpan().SequenceEqual(b.InputOrder));

    /// <summary>
    /// The rows of <paramref name="weights"/> (matrices [N, K] or vectors [N]) concatenated and named after them joined by '+', one tensor per
    /// sequence of sources for the whole process.
    /// </summary>
    internal static WeightInfo MergedWeight(List<WeightInfo> weights)
    {
        var entry = s_merged.GetValue(weights[0].Source, _ => new MergedWeights());
        for (int i = 1; i < weights.Count; i++)
        {
            entry = entry.Next.GetValue(weights[i].Source, _ => new MergedWeights());
        }

        lock (entry)
        {
            string name = string.Join("+", weights.Select(w => w.Name));
            var shape = new Shape([Dim.Of(weights.Sum(w => w.Shape[0].Fixed)), .. weights[0].Shape.Dims[1..]]);
            if (entry.Weight is not { } known || known.Name != name || !known.Shape.Equals(shape))
            {
                entry.Weight = known = WeightInfo.ConcatRows(name, weights);
            }

            return known;
        }
    }

    /// <summary>A node of the merged-weight cache: the merge of the sources on the path to it, and the longer paths.</summary>
    private sealed class MergedWeights
    {
        public ConditionalWeakTable<IWeightSource, MergedWeights> Next { get; } = [];

        public WeightInfo? Weight { get; set; }
    }
}
