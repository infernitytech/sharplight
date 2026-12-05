namespace Sharplight.Graph.Optimization;

/// <summary>
/// Collapses chains of views: <c>Reshape(Reshape(x))</c> becomes one reshape of <c>x</c>, <c>Permute(Permute(x))</c> one permutation
/// (an identity permutation is then removed by <see cref="IdentityElimination"/>), and <c>Slice(Slice(x))</c> along the same axis
/// one slice. A rewrite is applied only when the op's shape inference over the new operand reproduces the node's output type
/// and shape exactly, including symbolic dimensions; the inner view stays while other nodes use it.
/// </summary>
/// <remarks>
/// Also between two permutations, <c>Permute → Reshape → f → Reshape → Permute</c> with f a chain of value-wise ops (one-operand
/// elementwise ops, two-operand ones with a one-element other operand, each value read by the next op only) becomes
/// <c>Permute → f → Reshape(Reshape) → Permute</c>, f computing the same values in the first reshape's input layout: the reshapes then
/// collapse (an identity is removed) and <see cref="TransposeSinking"/> cancels the permutations. That is the round trip of a patch
/// convolution rewritten as a product (<see cref="QuantizedProducts"/>, #1703) back to [N, O, HO, WO], through its output's
/// quantize / dequantize ops, into the vision transformer's flatten and transpose to tokens.
/// </remarks>
internal sealed class ViewChainSimplification : IGraphPass
{
    /// <inheritdoc/>
    public string Name => GraphPasses.ViewChains;

    /// <inheritdoc/>
    public bool RepeatUntilStable => true;

    /// <summary>Longest chain of value-wise ops a reshape is moved past.</summary>
    private const int MaxChain = 8;

    /// <inheritdoc/>
    public ComputeGraph Run(ComputeGraph graph)
    {
        var rewriter = new GraphRewriter(graph);
        ValueUses? uses = null;
        foreach (var n in graph.Nodes)
        {
            if (n.Inputs.Length != 1 || n.Outputs.Length != 1 || n.Writes.Length > 0)
            {
                continue;
            }

            if (n.Op.Name == "Reshape" && n.Inputs[0].Producer is { } producer && producer.Op.Name != "Reshape"
                && rewriter.ProducerOf(n.Inputs[0]) == producer)
            {
                uses ??= new ValueUses(graph);
                if (ValueWiseChain(n, uses) is { } chain && EmitBelowReshape(n, chain, new GraphRewriter(graph)))
                {
                    EmitBelowReshape(n, chain, rewriter);
                }

                continue;
            }

            var inner = rewriter.ProducerOf(n.Inputs[0]);
            if (inner is null || inner.Op != n.Op || inner.Inputs.Length != 1)
            {
                continue;
            }

            var (_, innerAttributes) = rewriter.OpOf(inner);
            var source = rewriter.InputsOf(inner)[0];
            switch (n.Op.Name)
            {
                case "Reshape":
                    CollapseReshape(n, source, rewriter);
                    break;
                case "Permute":
                    CollapsePermute(n, innerAttributes, source, rewriter);
                    break;
                case "Slice":
                    CollapseSlice(n, innerAttributes, source, rewriter);
                    break;
            }
        }

        return rewriter.Build();
    }

    private static bool CollapseReshape(Node n, Value source, GraphRewriter rewriter)
    {
        // The outer reshape's own attributes usually describe the target directly; otherwise spell the target out.
        if (rewriter.TryRewrite(n, n.Op, n.Attributes, [source]))
        {
            return true;
        }

        var target = n.Output.Shape;
        if (target.Rank == 0)
        {
            return false;
        }

        var inner = target.Dims.Skip(1).Select(d => d.IsSymbolic ? -1L : d.Fixed).ToArray();
        if (inner.Contains(-1L))
        {
            return false;
        }

        if (!target[0].IsSymbolic)
        {
            return rewriter.TryRewrite(n, n.Op, Attributes.From(("shape", (long[])[target[0].Fixed, .. inner])), [source]);
        }

        bool keepsOuter = source.Rank > 0 && source.Shape[0] == target[0];
        var attributes = keepsOuter
            ? Attributes.From(("shape", (long[])[0, .. inner]))
            : Attributes.From(("shape", (long[])[0, .. inner]), ("outer_symbol", target[0].Symbol!));
        return rewriter.TryRewrite(n, n.Op, attributes, [source]);
    }

    /// <summary>
    /// For the reshape <paramref name="n"/> read by a permutation alone: the value-wise ops between it and an inner reshape of a
    /// permutation's output, nearest to <paramref name="n"/> first, ending with that inner reshape (see the remarks of the class);
    /// <see langword="null"/> when there is no such chain.
    /// </summary>
    private static List<Node>? ValueWiseChain(Node n, ValueUses uses)
    {
        if (uses.SoleReader(n.Output) is not { Op.Name: "Permute" })
        {
            return null;
        }

        var chain = new List<Node>();
        var v = n.Inputs[0];
        var reader = n;
        for (int depth = 0; depth <= MaxChain; depth++)
        {
            if (v.Producer is not { } p || uses.SoleReader(v) != reader || p.Writes.Length > 0 || p.Outputs.Length != 1)
            {
                return null;
            }

            if (p.Op.Name == "Reshape")
            {
                bool reshapesAPermutation = p.Inputs.Length == 1 && p.Inputs[0].Producer is { Op.Name: "Permute" };
                return chain.Count > 0 && reshapesAPermutation ? [.. chain, p] : null;
            }

            if (depth == MaxChain || MovingOperand(p) is not { } moving)
            {
                return null;
            }

            chain.Add(p);
            reader = p;
            v = moving;
        }

        return null;
    }

    /// <summary>The operand of a value-wise op that carries the tensor (the op's output has its shape and type layout), else null.</summary>
    private static Value? MovingOperand(Node p)
    {
        if (p.Op.Category != OpCategory.Elementwise)
        {
            return null;
        }

        if (p.Inputs.Length == 1)
        {
            return p.Op.Name is "Trilu" or "Reinterpret" || !p.Output.Shape.Equals(p.Inputs[0].Shape) ? null : p.Inputs[0];
        }

        if (p.Inputs.Length != 2 || !StandardOps.BinaryNames.Contains(p.Op.Name))
        {
            return null;
        }

        static bool OneElement(Value v) => GraphFacts.IsFullyStatic(v.Shape) && v.Shape.Elements() == 1;
        foreach (int side in (int[])[0, 1])
        {
            var x = p.Inputs[side];
            if (OneElement(p.Inputs[1 - side]) && !OneElement(x) && p.Output.Shape.Equals(x.Shape))
            {
                return x;
            }
        }

        return null;
    }

    /// <summary>Emits the value-wise ops of <paramref name="chain"/> over the inner reshape's input and rewrites <paramref name="n"/> to reshape their result.</summary>
    private static bool EmitBelowReshape(Node n, List<Node> chain, GraphRewriter rewriter)
    {
        var source = chain[^1].Inputs[0];
        try
        {
            for (int c = chain.Count - 2; c >= 0; c--)
            {
                var p = chain[c];
                var moving = MovingOperand(p)!;
                var inputs = p.Inputs.Select(v => v == moving ? source : v).ToArray();
                source = rewriter.InsertBefore(n, p.Op, p.Attributes, inputs, n.Group)[0];
            }
        }
        catch (ArgumentException)
        {
            return false;
        }

        return CollapseReshape(n, source, rewriter);
    }

    private static void CollapsePermute(Node n, Attributes innerAttributes, Value source, GraphRewriter rewriter)
    {
        var outer = n.Attributes.Get<int[]>("perm");
        var first = innerAttributes.Get<int[]>("perm");
        if (outer.Length != first.Length)
        {
            return;
        }

        var composed = outer.Select(p => first[p]).ToArray();
        rewriter.TryRewrite(n, n.Op, n.Attributes.With("perm", composed), [source]);
    }

    private static void CollapseSlice(Node n, Attributes innerAttributes, Value source, GraphRewriter rewriter)
    {
        int rank = source.Rank;
        int axis = Normalize(n.Attributes.Get<int>("axis"), rank);
        int innerAxis = Normalize(innerAttributes.Get<int>("axis"), rank);
        if (axis != innerAxis || source.Shape[axis].IsSymbolic)
        {
            return;
        }

        long start = innerAttributes.Get<long>("start") + n.Attributes.Get<long>("start");
        long length = n.Attributes.Get<long>("length");
        long innerEnd = innerAttributes.Get<long>("start") + innerAttributes.Get<long>("length");
        if (start < 0 || start + length > innerEnd)
        {
            return;
        }

        var attributes = Attributes.From(("axis", axis), ("start", start), ("length", length));
        rewriter.TryRewrite(n, n.Op, attributes, [source]);
    }

    private static int Normalize(int axis, int rank) => axis < 0 ? axis + rank : axis;
}
