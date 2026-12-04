using Sharplight.Tensors;

namespace Sharplight.Graph.Optimization;

/// <summary>
/// Replaces attention written out with elementary ops, <c>BatchMatMul(Softmax(BatchMatMul(Q, Kᵀ) · α [+ mask]), V)</c> over the
/// last axis (encoder exports, traced <c>q @ k.transpose(-2, -1)</c> modules), by one fused <c>Attention</c> node, which providers
/// run as flash attention. Forms:
/// <list type="bullet">
/// <item>rank-4 products [B, H, S, D]; rank-3 ones [B·H, S, D] are split back into B and H when all operands are reshaped from rank 4
/// (else each batch entry is one head);</item>
/// <item>grouped-query attention whose query heads are folded into rows ([B, Hq, S, D] reshaped to [B, Hkv, Hq/Hkv · S, D], the scores
/// reshaped to [B, Hq, S, T] for softmax and mask and back);</item>
/// <item>K given transposed (<c>trans_b</c>) or not; a constant scale folded into the product's alpha (<see cref="ScaleFolding"/>) or
/// the softmax's scale;</item>
/// <item>an additive mask broadcast to the scores [B, H, S, T]: a key-padding bias [B, 1, 1, T] (also tiled over the heads), or at
/// batch 1 one [S, T] mask for all heads.</item>
/// </list>
/// The batch runs as the batched form of the op (<see cref="BatchedAttention"/>). The probabilities and every reshape between them and
/// the product with V must be read by nothing else. The result matches the decomposed form within f32 rounding (the softmax is
/// evaluated online); the elementary nodes are left to <see cref="DeadNodeElimination"/>.
/// </summary>
internal sealed class AttentionFusion : IGraphPass
{
    /// <inheritdoc/>
    public string Name => GraphPasses.AttentionFusion;

    /// <inheritdoc/>
    public bool RepeatUntilStable => true;

    /// <inheritdoc/>
    public ComputeGraph Run(ComputeGraph graph)
    {
        var uses = new ValueUses(graph);
        var rewriter = new GraphRewriter(graph);
        foreach (var n in graph.Nodes)
        {
            if (Match(n, uses) is not { } match)
            {
                continue;
            }

            // Dry run first: an emission that fails half way would leave dead insertions behind.
            if (Emit(match, new GraphRewriter(graph)))
            {
                Emit(match, rewriter);
            }
        }

        return rewriter.Build();
    }

    /// <summary>The operands of a matched attention ending in the <c>P · V</c> product <see cref="Matched.Node"/>.</summary>
    private sealed record Matched(Node Node, Value Q, Value K, bool KeysTransposed, Value V, Value? Mask, float Scale, Shape Scores);

    private static Matched? Match(Node n, ValueUses uses)
    {
        if (n.Op.Name != "BatchMatMul" || n.Writes.Length > 0 || n.Attributes.Get("trans_a", false) || n.Attributes.Get("trans_b", false)
            || n.Attributes.Get("alpha", 1f) != 1f)
        {
            return null;
        }

        var probabilities = n.Inputs[0];
        var v = n.Inputs[1];
        if (v.Kind is ValueKind.Constant or ValueKind.Weight || v.Type != DataType.F32
            || SoftmaxOf(probabilities, n, uses) is not { } softmax || softmax.Attributes.Get("log", false))
        {
            return null;
        }

        var scores = softmax.Inputs[0];
        float softmaxScale = softmax.Attributes.Get("scale", 1f);
        Value? mask = null;
        Node? product;
        if (scores.Producer is { Op.Name: "Add" } add)
        {
            int side = ProductOf(add.Inputs[0]) is not null && add.Inputs[0].Shape.Equals(scores.Shape) ? 0
                : ProductOf(add.Inputs[1]) is not null && add.Inputs[1].Shape.Equals(scores.Shape) ? 1 : -1;
            if (side < 0 || softmaxScale != 1f)
            {
                return null;
            }

            mask = add.Inputs[1 - side];
            product = ProductOf(add.Inputs[side]);
        }
        else
        {
            product = ProductOf(scores);
        }

        if (product is null || product.Attributes.Get("trans_a", false) || scores.Type != DataType.F32 || (mask is not null && mask.Type != DataType.F32)
            || !probabilities.Shape.Equals(product.Output.Shape))
        {
            return null;
        }

        return new Matched(n, product.Inputs[0], product.Inputs[1], product.Attributes.Get("trans_b", false), v, mask,
            product.Attributes.Get("alpha", 1f) * softmaxScale, scores.Shape);
    }

    /// <summary>
    /// The Softmax whose probabilities <paramref name="reader"/> reads as <paramref name="p"/>, directly or through Reshapes; every value on
    /// the way is read by its next node alone.
    /// </summary>
    private static Node? SoftmaxOf(Value p, Node reader, ValueUses uses)
    {
        for (int depth = 0; depth < 4; depth++)
        {
            if (!uses.OnlyReadBy(p, reader) || p.Producer is not { } producer)
            {
                return null;
            }

            if (producer.Op.Name == "Softmax")
            {
                return producer;
            }

            if (producer.Op.Name != "Reshape")
            {
                return null;
            }

            reader = producer;
            p = producer.Inputs[0];
        }

        return null;
    }

    /// <summary>The <c>BatchMatMul</c> producing <paramref name="x"/>, directly or through Reshapes.</summary>
    private static Node? ProductOf(Value x)
    {
        for (int depth = 0; depth < 4 && x.Producer is { } p; depth++)
        {
            if (p.Op.Name == "BatchMatMul")
            {
                return p;
            }

            if (p.Op.Name != "Reshape")
            {
                return null;
            }

            x = p.Inputs[0];
        }

        return null;
    }

    /// <summary>Emits the fused attention for <paramref name="m"/> and rewrites its <c>P · V</c> node to read it.</summary>
    /// <returns>Whether the shapes fit the fused op (false: <paramref name="rewriter"/> may hold partial insertions).</returns>
    private static bool Emit(Matched m, GraphRewriter rewriter)
    {
        var e = new NodeEmitter(rewriter, m.Node);
        var (a, b, v) = (m.Q, m.K, m.V);
        int rank = m.Node.Output.Rank;
        if (rank is not (3 or 4) || a.Rank != rank || b.Rank != rank || v.Rank != rank || a.Shape[-2].IsSymbolic || a.Shape[-1].IsSymbolic
            || b.Shape[-2].IsSymbolic || b.Shape[-1].IsSymbolic || v.Shape[-1].IsSymbolic)
        {
            return false;
        }

        try
        {
            var outShape = m.Node.Output.Shape;
            if (rank == 4)
            {
                var k4 = m.KeysTransposed ? b : e.Permute(b, [0, 1, 3, 2]);
                var q4 = a;
                long rows = a.Shape[2].Fixed;
                if (!m.Scores.Equals(outShape.WithLast(m.Scores[-1])))
                {
                    // Grouped query heads: [B, Hkv, G·S, D] holds [B, Hq = Hkv·G, S, D]; the scores are [B, Hq, S, T].
                    if (m.Scores.Rank != 4 || m.Scores[1].IsSymbolic || m.Scores[2].IsSymbolic || m.Scores[0] != a.Shape[0]
                        || a.Shape[1].IsSymbolic || m.Scores[1].Fixed % a.Shape[1].Fixed != 0
                        || m.Scores[1].Fixed / a.Shape[1].Fixed * m.Scores[2].Fixed != rows)
                    {
                        return false;
                    }

                    q4 = e.ReshapeOuter(a, a.Shape[0], m.Scores[1].Fixed, m.Scores[2].Fixed, a.Shape[3].Fixed);
                }

                if (Fused(e, q4, k4, v, m.Scale, m.Mask) is not { } y4)
                {
                    return false;
                }

                return ReferenceEquals(q4, a)
                    ? e.Finish(StandardOps.Permute, Attributes.From(("perm", new[] { 0, 2, 1, 3 })), y4.Unpermuted)
                    : e.Finish(StandardOps.Reshape, NodeEmitter.ReshapeAttributes(y4.Permuted, outShape[0], outShape[1].Fixed, outShape[2].Fixed, outShape[3].Fixed), y4.Permuted);
            }

            if (m.Mask is not null || !m.Scores.Equals(outShape.WithLast(m.Scores[-1])))
            {
                return false;
            }

            // Rank 3 [B·H, R, D]: split into B and H when every operand is reshaped from rank 4, else one head per batch entry.
            Value q4r;
            Value k4r;
            Value v4r;
            var keysUnmerged = m.KeysTransposed ? Unmerged(b) : Unmerged(b) is { } bt ? e.Permute(bt, [0, 1, 3, 2]) : null;
            if (Unmerged(a) is { } qu && keysUnmerged is { } ku && Unmerged(v) is { } vu
                && qu.Shape[0] == ku.Shape[0] && qu.Shape[1] == ku.Shape[1] && qu.Shape[0] == vu.Shape[0] && qu.Shape[1] == vu.Shape[1])
            {
                (q4r, k4r, v4r) = (qu, ku, vu);
            }
            else
            {
                var keys = m.KeysTransposed ? b : e.Permute(b, [0, 2, 1]);
                (q4r, k4r, v4r) = (ToHeads(e, a), ToHeads(e, keys), ToHeads(e, v));
            }

            if (Fused(e, q4r, k4r, v4r, m.Scale, null) is not { } y)
            {
                return false;
            }

            return e.Finish(StandardOps.Reshape, NodeEmitter.ReshapeAttributes(y.Permuted, outShape[0], outShape[1].Fixed, outShape[2].Fixed), y.Permuted);
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException or NotSupportedException)
        {
            return false;
        }
    }

    /// <summary>
    /// Bidirectional attention of q [B, Hq, S, D] over k [B, Hkv, T, D] / v [B, Hkv, T, Dv] with an optional additive mask broadcastable
    /// to [B, Hq, S, T], as one Attention node (the batched form for B ≠ 1). Returns its output as [B, S, Hq, Dv] (<c>Unpermuted</c>) and
    /// [B, Hq, S, Dv] (<c>Permuted</c>, a view), or null when the shapes or the mask do not fit the fused op.
    /// </summary>
    private static (Value Unpermuted, Value Permuted)? Fused(NodeEmitter e, Value q4, Value k4, Value v4, float scale, Value? mask)
    {
        if (q4.Rank != 4 || k4.Rank != 4 || v4.Rank != 4
            || q4.Shape.Dims[1..].Any(x => x.IsSymbolic) || k4.Shape.Dims[1..].Any(x => x.IsSymbolic) || v4.Shape.Dims[1..].Any(x => x.IsSymbolic)
            || q4.Shape[0] != k4.Shape[0] || q4.Shape[0] != v4.Shape[0] || k4.Shape[1] != v4.Shape[1] || k4.Shape[2] != v4.Shape[2]
            || q4.Shape[3] != k4.Shape[3] || q4.Type != DataType.F32 || k4.Type != DataType.F32 || v4.Type != DataType.F32)
        {
            return null;
        }

        var batch = q4.Shape[0];
        long heads = q4.Shape[1].Fixed;
        long kvHeads = k4.Shape[1].Fixed;
        long s = q4.Shape[2].Fixed;
        long t = k4.Shape[2].Fixed;
        long d = q4.Shape[3].Fixed;
        long dv = v4.Shape[3].Fixed;
        if (heads % kvHeads != 0 || d % 8 != 0 || dv % 8 != 0)
        {
            return null;
        }

        Value? maskOperand = null;
        if (mask is not null && (maskOperand = MaskOperand(e, mask, batch, s, t)) is null)
        {
            return null;
        }

        var attributes = Attributes.From(("scale", scale), ("causal", false));
        if (batch != Dim.Of(1))
        {
            attributes = attributes.With(BatchedAttention.RowsAttribute, s).With(BatchedAttention.KeysAttribute, t);
        }

        List<Value> operands = [Rows(e, q4, batch, s, heads, d), Rows(e, k4, batch, t, kvHeads, d), Rows(e, v4, batch, t, kvHeads, dv)];
        if (maskOperand is not null)
        {
            operands.Add(maskOperand);
        }

        var y = e.Insert(StandardOps.Attention, attributes, [.. operands]);

        // [B·S, H, Dv] → [B, S, H, Dv] (→ [B, H, S, Dv]).
        var unpermuted = e.ReshapeOuter(y, batch, s, heads, dv);
        return (unpermuted, e.Permute(unpermuted, [0, 2, 1, 3]));
    }

    /// <summary>
    /// The mask operand of the fused attention for an additive mask broadcast to scores [B, H, S, T]: a key bias [B·T] when the mask only
    /// varies by batch entry and key, or the [S, T] mask at batch 1; null when the mask has another shape.
    /// </summary>
    private static Value? MaskOperand(NodeEmitter e, Value mask, Dim batch, long s, long t)
    {
        mask = HeadInvariantSource(mask);
        if (mask.Rank > 4)
        {
            return null;
        }

        var dims = Enumerable.Repeat(Dim.Of(1), 4 - mask.Rank).Concat(mask.Shape.Dims).ToArray();
        if (dims[1] != Dim.Of(1) || dims[3] != Dim.Of(t))
        {
            return null;
        }

        if (dims[2] == Dim.Of(1) && (dims[0] == batch || (dims[0] == Dim.Of(1) && batch == Dim.Of(1))))
        {
            return e.ReshapeOuter(mask, batch * Dim.Of(t));
        }

        return dims[2] == Dim.Of(s) && dims[0] == Dim.Of(1) && batch == Dim.Of(1) ? e.ReshapeOuter(mask, Dim.Of(s), t) : null;
    }

    /// <summary>
    /// The value a rank-4 mask [B, H, S, T] repeats over its heads (a Tile repeating only axis 1 of a [B, 1, S, T] value: onnxruntime GenAI
    /// exports tile the attention bias over the heads), else <paramref name="mask"/>.
    /// </summary>
    private static Value HeadInvariantSource(Value mask)
    {
        while (mask is { Rank: 4, Producer: { Op.Name: "Tile" } tile } && tile.Inputs[0].Shape[1] == Dim.Of(1)
               && tile.Attributes.Get<long[]>("repeats") is [1, _, 1, 1])
        {
            mask = tile.Inputs[0];
        }

        return mask;
    }

    /// <summary>[B, H, R, D] → the attention row layout [B·R, H, D] (a view when the source is [B, R, H, D] in memory).</summary>
    private static Value Rows(NodeEmitter e, Value x4, Dim batch, long rows, long heads, long d)
        => heads == 1
            ? e.ReshapeOuter(x4, batch * Dim.Of(rows), 1, d)
            : e.ReshapeOuter(e.Permute(x4, [0, 2, 1, 3]), batch * Dim.Of(rows), heads, d);

    /// <summary>[B, R, D] as [B, 1, R, D] (one head per batch entry).</summary>
    private static Value ToHeads(NodeEmitter e, Value x3) => e.ReshapeOuter(x3, x3.Shape[0], 1, x3.Shape[1].Fixed, x3.Shape[2].Fixed);

    /// <summary>The rank-4 [B, H, R, D] value a rank-3 [B·H, R, D] operand was reshaped from, or null.</summary>
    private static Value? Unmerged(Value x3)
    {
        if (x3.Producer is not { Op.Name: "Reshape" } reshape || reshape.Inputs[0] is not { Rank: 4 } u)
        {
            return null;
        }

        return u.Shape[2] == x3.Shape[1] && u.Shape[3] == x3.Shape[2] && !u.Shape[1].IsSymbolic && u.Shape[0] * u.Shape[1] == x3.Shape[0] ? u : null;
    }
}
