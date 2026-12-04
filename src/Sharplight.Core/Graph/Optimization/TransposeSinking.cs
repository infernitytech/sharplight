namespace Sharplight.Graph.Optimization;

/// <summary>
/// Moves a permutation (<c>Permute</c>, an exported Transpose) down past the elementwise ops and last-axis normalizations that read it, when
/// that takes it to a place where it disappears:
/// <list type="bullet">
/// <item>another permutation: the two become one (<see cref="ViewChainSimplification"/>), or nothing when they cancel
/// (<see cref="IdentityElimination"/>), as in the NHWC ↔ NCHW round trips of traced vision models;</item>
/// <item>an operand of a <c>BatchMatMul</c>, when the permutation only swaps the last two axes: the product reads the operand transposed
/// (<c>trans_a</c> / <c>trans_b</c>).</item>
/// </list>
/// The ops on the way may be one-operand elementwise ops (activations, casts, <c>Scale</c>, <c>Clip</c>), two-operand elementwise ops whose
/// other operand is a one-element value, a constant (permuted back, then folded by <see cref="ConstantFolding"/>) or the same permutation
/// of another value, and <c>LayerNorm</c> / <c>RmsNorm</c> / <c>L2Norm</c> / <c>Softmax</c> when the permutation keeps the last axis. Every
/// value on the way must be read by its next node alone. Without such an end the graph stays as it is (a permutation that merely moves
/// costs the same). The ops compute the same values in another order, so results are bit-identical; the bypassed nodes are left to
/// <see cref="DeadNodeElimination"/>.
/// </summary>
internal sealed class TransposeSinking : IGraphPass
{
    /// <summary>Longest chain of ops a permutation is moved past.</summary>
    private const int MaxChain = 8;

    /// <inheritdoc/>
    public string Name => GraphPasses.TransposeSinking;

    /// <inheritdoc/>
    public bool RepeatUntilStable => true;

    /// <inheritdoc/>
    public ComputeGraph Run(ComputeGraph graph)
    {
        var uses = new ValueUses(graph);
        var rewriter = new GraphRewriter(graph);
        var claimed = new HashSet<Node>();
        foreach (var p in graph.Nodes)
        {
            if (p.Op.Name != "Permute" || p.Inputs.Length != 1 || p.Writes.Length > 0 || claimed.Contains(p)
                || Match(p, uses) is not { } match || match.Chain.Any(claimed.Contains) || claimed.Contains(match.End))
            {
                continue;
            }

            // Dry run first: an emission that fails half way would leave dead insertions behind.
            if (Emit(match, new GraphRewriter(graph)) && Emit(match, rewriter))
            {
                claimed.Add(p);
                claimed.UnionWith(match.Chain);
                claimed.Add(match.End);
            }
        }

        return rewriter.Build();
    }

    /// <summary>A permutation <see cref="Permutation"/> of <see cref="Source"/>, the ops it moves past and the node where it ends.</summary>
    private sealed record Matched(Node Permutation, Value Source, int[] Perm, List<Node> Chain, Node End);

    private static Matched? Match(Node p, ValueUses uses)
    {
        var perm = p.Attributes.Get<int[]>("perm");
        int rank = perm.Length;
        var chain = new List<Node>();
        var current = p.Output;
        for (int depth = 0; depth <= MaxChain; depth++)
        {
            if (uses.SoleReader(current) is not { } reader || reader.Writes.Length > 0 || reader.Outputs.Length != 1)
            {
                return null;
            }

            if (reader.Op.Name == "Permute" && reader.Inputs.Length == 1)
            {
                return new Matched(p, p.Inputs[0], perm, chain, reader);
            }

            if (reader.Op.Name == "BatchMatMul" && SwapsLastTwo(perm) && reader.Inputs[0] != reader.Inputs[1])
            {
                return new Matched(p, p.Inputs[0], perm, chain, reader);
            }

            if (depth == MaxChain || !Passes(reader, current, perm, rank))
            {
                return null;
            }

            chain.Add(reader);
            current = reader.Output;
        }

        return null;
    }

    /// <summary>Whether a permutation can move past <paramref name="n"/>, which reads the permuted <paramref name="current"/>.</summary>
    private static bool Passes(Node n, Value current, int[] perm, int rank)
    {
        if (!n.Output.Shape.Equals(current.Shape) || n.Output.Rank != rank)
        {
            return false;
        }

        switch (n.Op.Category)
        {
            case OpCategory.Elementwise when n.Inputs.Length == 1:
                return n.Op.Name is not ("Trilu" or "Reinterpret");
            case OpCategory.Elementwise when n.Inputs.Length == 2 && StandardOps.BinaryNames.Contains(n.Op.Name):
                var other = n.Inputs[0] == current ? n.Inputs[1] : n.Inputs[0];
                return other != current && OtherOperand(other, perm) is not null;
            case OpCategory.Reduction when n.Op.Name is "LayerNorm" or "RmsNorm" or "L2Norm" or "Softmax" && n.Inputs[0] == current
                                           && n.Inputs.Skip(1).All(v => v != current):
                return perm[rank - 1] == rank - 1;
            default:
                return false;
        }
    }

    /// <summary>How the other operand of a two-operand op is brought into the unpermuted layout, or <see langword="null"/>.</summary>
    private static OtherKind? OtherOperand(Value other, int[] perm)
    {
        if (GraphFacts.IsFullyStatic(other.Shape) && other.Shape.Elements() == 1)
        {
            return OtherKind.AsIs;
        }

        if (other.Producer is { Op.Name: "Permute" } q && q.Inputs.Length == 1 && q.Attributes.Get<int[]>("perm").AsSpan().SequenceEqual(perm))
        {
            return OtherKind.Source;
        }

        return other.Kind == ValueKind.Constant && other.ConstantData is not null && other.Rank <= perm.Length && GraphFacts.IsFullyStatic(other.Shape)
            ? OtherKind.Inverse
            : null;
    }

    /// <summary>Emits the chain over the unpermuted source and rewrites the end node to read it.</summary>
    /// <returns>Whether the emission fit (false: <paramref name="rewriter"/> may hold partial insertions).</returns>
    private static bool Emit(Matched m, GraphRewriter rewriter)
    {
        var e = new NodeEmitter(rewriter, m.End);
        int rank = m.Perm.Length;
        var inverse = new int[rank];
        for (int i = 0; i < rank; i++)
        {
            inverse[m.Perm[i]] = i;
        }

        try
        {
            var current = m.Permutation.Output;
            var source = m.Source;
            int[]? composed = null;
            if (m.End.Op.Name == "Permute")
            {
                var outer = m.End.Attributes.Get<int[]>("perm");
                if (outer.Length != rank)
                {
                    return false;
                }

                composed = [.. outer.Select(i => m.Perm[i])];
            }

            // When the permutations cancel, the end node becomes the chain's last op (it keeps its value, which may be a graph output).
            bool cancels = composed is not null && m.Chain.Count > 0 && composed.Select((p, k) => p == k).All(same => same);
            for (int c = 0; c < m.Chain.Count; c++)
            {
                var n = m.Chain[c];
                var inputs = n.Inputs.Select(v => v == current ? source : v).ToArray();
                if (n.Op.Category == OpCategory.Elementwise && n.Inputs.Length == 2)
                {
                    int other = n.Inputs[0] == current ? 1 : 0;
                    inputs[other] = OtherOperand(n.Inputs[other], m.Perm) switch
                    {
                        OtherKind.AsIs => n.Inputs[other],
                        OtherKind.Source => n.Inputs[other].Producer!.Inputs[0],
                        OtherKind.Inverse => e.Permute(Padded(e, n.Inputs[other], rank), inverse),
                        _ => throw new InvalidOperationException("Not a movable operand."),
                    };
                }

                if (cancels && c == m.Chain.Count - 1)
                {
                    return e.Finish(n.Op, n.Attributes, inputs);
                }

                source = e.Insert(n.Op, n.Attributes, inputs);
                current = n.Output;
            }

            if (composed is not null)
            {
                return e.Finish(StandardOps.Permute, m.End.Attributes.With("perm", composed), source);
            }

            // BatchMatMul: the operand is read transposed instead.
            int side = m.End.Inputs[0] == current ? 0 : 1;
            string flag = side == 0 ? "trans_a" : "trans_b";
            var operands = m.End.Inputs.Select((v, k) => k == side ? source : v).ToArray();
            return e.Finish(m.End.Op, m.End.Attributes.With(flag, !m.End.Attributes.Get(flag, false)), operands);
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException or NotSupportedException)
        {
            return false;
        }
    }

    /// <summary><paramref name="v"/> reshaped to rank <paramref name="rank"/> by leading ones (itself when it has that rank).</summary>
    private static Value Padded(NodeEmitter e, Value v, int rank)
        => v.Rank == rank
            ? v
            : e.Insert(StandardOps.Reshape, Attributes.From(("shape", (long[])[.. Enumerable.Repeat(1L, rank - v.Rank), .. v.Shape.Dims.Select(d => d.Fixed)])), v);

    /// <summary>Whether a permutation swaps the last two axes and keeps the others.</summary>
    private static bool SwapsLastTwo(int[] perm)
    {
        int rank = perm.Length;
        if (rank < 2 || perm[rank - 1] != rank - 2 || perm[rank - 2] != rank - 1)
        {
            return false;
        }

        for (int i = 0; i < rank - 2; i++)
        {
            if (perm[i] != i)
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>How the other operand of a two-operand op on the way is rewritten.</summary>
    private enum OtherKind
    {
        /// <summary>A one-element value, used unchanged.</summary>
        AsIs,

        /// <summary>The same permutation of another value: its source is used.</summary>
        Source,

        /// <summary>A constant, permuted back (padded to the rank first).</summary>
        Inverse,
    }
}
