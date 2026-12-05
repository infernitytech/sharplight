using Sharplight.Models;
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
/// batch 1 one [S, T] mask for all heads; also added to rank-3 scores reshaped to [B, H, S, T] for it (BART-style encoders);</item>
/// <item>a masked_fill <c>Where(cond, fill, scores)</c> with a fill of at most −10⁴ (−inf, finfo.min), read as the additive mask
/// <c>Where(cond, fill, 0)</c>;</item>
/// <item>at batch 1, a constant causal mask (0 on and below the diagonal, removed above it; what a Range / Less / Where mask folds to)
/// becomes the op's <c>causal</c> form without a mask operand;</item>
/// <item>for self-attention at any batch, a constant per-head bias [1, H, S, S] that depends only on the key − query distance (T5's relative position bias,
/// which the exporter folds to a tensor; also summed with a mask) becomes the op's <c>position_bias</c> / <c>position_bias_range</c>
/// (<see cref="AttentionScoreTerms.DistanceBias"/>);</item>
/// <item>for self-attention at any batch, DeBERTa's disentangled terms, c2p <c>GatherElements(Q · Krᵀ, index) / c</c> and p2c
/// <c>GatherElements(K · Qrᵀ, index)ᵀ / c</c> with a constant index by distance, become the op's <see cref="DisentangledAttention"/> bias;
/// the probabilities zeroed after the softmax where the fill applies (XSoftmax) become the output zeroed for rows without a visible key.</item>
/// </list>
/// <c>torch.nn.MultiheadAttention</c> exports (sequence-first [S, B·H, D] heads transposed to [B·H, S, D], the query scaled before the
/// product by <see cref="ScaleFolding"/>) take the rank-3 form.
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

    /// <summary>
    /// The operands of a matched attention ending in the <c>P · V</c> product <see cref="Matched.Node"/>. <see cref="Terms"/> are the additive
    /// terms on the scores (masks, distance biases, disentangled terms), each with the shape of the scores it is added to; a fill
    /// (<see cref="FillCondition"/>: <c>Where(cond, fill, scores)</c>, the masked_fill form, with the fill where the condition is
    /// <see cref="FillWhenTrue"/>) may join them. <see cref="Scores"/> is the shape the outermost mask is applied at; <see cref="ZeroFilled"/>:
    /// the probabilities are zeroed where the fill applies (<c>Where(cond, 0, P)</c>, DeBERTa's XSoftmax), so rows without a visible key give 0.
    /// </summary>
    private sealed record Matched(Node Node, Value Q, Value K, bool KeysTransposed, Value V, IReadOnlyList<(Value Term, Shape At)> Terms, float Scale,
        Shape Scores, Value? FillCondition = null, bool FillWhenTrue = true, float Fill = 0, bool ZeroFilled = false);

    /// <summary>Smallest fill a masked_fill may use to count as removing the key (−10⁴ in fp16-era exports, finfo.min, −inf).</summary>
    private const float MaskedFill = -1e4f;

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
            || SoftmaxOf(probabilities, n, uses, out var zeroFill) is not { } softmax || softmax.Attributes.Get("log", false))
        {
            return null;
        }

        var scores = softmax.Inputs[0];
        float softmaxScale = softmax.Attributes.Get("scale", 1f);

        // Peel additive terms and a masked_fill off the scores down to the Q·Kᵀ product; each may be applied at another rank than the softmax
        // (rank-3 [B·H, S, T] scores reshaped to [B, H, S, T] for the mask).
        var terms = new List<(Value, Shape)>();
        Value? condition = null;
        bool fillWhenTrue = true;
        float fill = 0;
        Shape? masked = null;
        Node? product = null;
        var x = scores;
        for (int depth = 0; depth < 8 && product is null; depth++)
        {
            var level = SkipReshapes(x);
            if (level.Producer is { Op.Name: "BatchMatMul" } p)
            {
                product = p;
            }
            else if (level.Producer is { Op.Name: "Add", Inputs.Length: 2 } add && ScoresSide(add, level.Shape) is int side and >= 0)
            {
                terms.Add((add.Inputs[1 - side], level.Shape));
                masked ??= level.Shape;
                x = add.Inputs[side];
            }
            else if (level.Producer is { Op.Name: "Where" } where && condition is null && FillOf(where) is var (branch, value, whenTrue)
                     && where.Inputs[branch].Shape.Equals(level.Shape))
            {
                (condition, fill, fillWhenTrue) = (where.Inputs[0], value, whenTrue);
                masked ??= level.Shape;
                x = where.Inputs[branch];
            }
            else
            {
                return null;
            }
        }

        if (product is null || product.Attributes.Get("trans_a", false) || scores.Type != DataType.F32 || terms.Any(t => t.Item1.Type != DataType.F32)
            || ((terms.Count > 0 || condition is not null) && softmaxScale != 1f) || !probabilities.Shape.Equals(product.Output.Shape))
        {
            return null;
        }

        // The probabilities zeroed after the softmax must be zeroed where the fill removed the keys.
        if (zeroFill is var (zeroCondition, zeroWhenTrue) && (!ReferenceEquals(zeroCondition, condition) || zeroWhenTrue != fillWhenTrue))
        {
            return null;
        }

        return new Matched(n, product.Inputs[0], product.Inputs[1], product.Attributes.Get("trans_b", false), v, terms,
            product.Attributes.Get("alpha", 1f) * softmaxScale, masked ?? scores.Shape, condition, fillWhenTrue, fill, zeroFill is not null);
    }

    /// <summary>
    /// The operand of an Add on the scores that carries the scores (in the scores' shape, leading to the Q·Kᵀ product through Reshapes, Adds
    /// and fills), or −1 when neither or both do.
    /// </summary>
    private static int ScoresSide(Node add, Shape shape)
    {
        bool first = add.Inputs[0].Shape.Equals(shape) && ReachesProduct(add.Inputs[0], 0);
        bool second = add.Inputs[1].Shape.Equals(shape) && ReachesProduct(add.Inputs[1], 0);
        return first == second ? -1 : first ? 0 : 1;
    }

    private static bool ReachesProduct(Value x, int depth)
    {
        x = SkipReshapes(x);
        if (depth > 6 || x.Producer is not { } p)
        {
            return false;
        }

        return p.Op.Name switch
        {
            "BatchMatMul" => true,
            "Add" when p.Inputs.Length == 2 => ReachesProduct(p.Inputs[0], depth + 1) || ReachesProduct(p.Inputs[1], depth + 1),
            "Where" when FillOf(p) is var (branch, _, _) => ReachesProduct(p.Inputs[branch], depth + 1),
            _ => false,
        };
    }

    /// <summary>
    /// For <c>Where(cond, a, b)</c> with one of a, b a one-element constant at most <see cref="MaskedFill"/>: the index of the other branch, the
    /// fill and whether it is taken where the condition holds.
    /// </summary>
    private static (int Branch, float Fill, bool WhenTrue)? FillOf(Node where)
    {
        if (where.Inputs.Length != 3)
        {
            return null;
        }

        for (int k = 1; k <= 2; k++)
        {
            if (PatternValues.Scalar(where.Inputs[k]) is { } value && value <= MaskedFill && PatternValues.Scalar(where.Inputs[3 - k]) is null)
            {
                return (3 - k, (float)value, k == 1);
            }
        }

        return null;
    }

    /// <summary>The value <paramref name="x"/> is reshaped from, through any number of Reshapes (at most four).</summary>
    private static Value SkipReshapes(Value x)
    {
        for (int depth = 0; depth < 4 && x.Producer is { Op.Name: "Reshape" } r; depth++)
        {
            x = r.Inputs[0];
        }

        return x;
    }

    /// <summary>
    /// The Softmax whose probabilities <paramref name="reader"/> reads as <paramref name="p"/>, directly or through Reshapes and at most one
    /// <c>Where(cond, 0, P)</c> zeroing them (<paramref name="zeroFill"/>: its condition and whether it zeroes where the condition holds); every
    /// value on the way is read by its next node alone.
    /// </summary>
    private static Node? SoftmaxOf(Value p, Node reader, ValueUses uses, out (Value Condition, bool WhenTrue)? zeroFill)
    {
        zeroFill = null;
        for (int depth = 0; depth < 5; depth++)
        {
            if (!uses.OnlyReadBy(p, reader) || p.Producer is not { } producer)
            {
                return null;
            }

            if (producer.Op.Name == "Softmax")
            {
                return producer;
            }

            if (producer.Op.Name == "Where" && zeroFill is null && producer.Inputs.Length == 3 && producer.Inputs[0].Shape.Rank <= p.Rank)
            {
                int zero = PatternValues.IsScalar(producer.Inputs[1], 0) ? 1 : PatternValues.IsScalar(producer.Inputs[2], 0) ? 2 : -1;
                if (zero < 0 || !producer.Inputs[3 - zero].Shape.Equals(p.Shape))
                {
                    return null;
                }

                zeroFill = (producer.Inputs[0], zero == 1);
                reader = producer;
                p = producer.Inputs[3 - zero];
                continue;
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
            if (Sort(m, a, b) is not { } bias)
            {
                return false;
            }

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

                if (Fused(e, rewriter, q4, k4, v, m.Scale, bias) is not { } y4)
                {
                    return false;
                }

                return ReferenceEquals(q4, a)
                    ? e.Finish(StandardOps.Permute, Attributes.From(("perm", new[] { 0, 2, 1, 3 })), y4.Unpermuted)
                    : e.Finish(StandardOps.Reshape, NodeEmitter.ReshapeAttributes(y4.Permuted, outShape[0], outShape[1].Fixed, outShape[2].Fixed, outShape[3].Fixed), y4.Permuted);
            }

            // A mask applied to the scores reshaped to [B, H, S, T] needs the operands split into those B and H.
            bool masked = bias.Masks.Count > 0 || bias.FillCondition is not null;
            if (masked ? m.Scores.Rank != 4 || m.Scores[0] * m.Scores[1] != outShape[0] || m.Scores[2] != outShape[1]
                : !m.Scores.Equals(outShape.WithLast(m.Scores[-1])))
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
            else if (!masked)
            {
                var keys = m.KeysTransposed ? b : e.Permute(b, [0, 2, 1]);
                (q4r, k4r, v4r) = (ToHeads(e, a), ToHeads(e, keys), ToHeads(e, v));
            }
            else
            {
                return false;
            }

            if (masked && (q4r.Shape[0] != m.Scores[0] || q4r.Shape[1] != m.Scores[1]))
            {
                return false;
            }

            if (Fused(e, rewriter, q4r, k4r, v4r, m.Scale, bias) is not { } y)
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
    /// The score terms of a match by kind: <see cref="ScoreBias.Masks"/> (additive masks and distance biases, applied at the match's scores
    /// shape), the masked_fill and DeBERTa's disentangled terms (<see cref="AttentionScoreTerms.Gather"/>: c2p gathers rows of a product of
    /// Q, p2c transposed rows of a product of K). Null when a term fits none of them.
    /// </summary>
    private static ScoreBias? Sort(Matched m, Value q, Value k)
    {
        var masks = new List<Value>();
        AttentionScoreTerms.Gathered? c2p = null;
        AttentionScoreTerms.Gathered? p2c = null;
        var addends = new List<Value>();
        foreach (var (term, at) in m.Terms)
        {
            addends.Clear();
            AttentionScoreTerms.Addends(term, addends);
            foreach (var addend in addends)
            {
                if (at.Rank >= 2 && !at[-1].IsSymbolic && AttentionScoreTerms.Gather(addend, at[-1].Fixed) is { } g)
                {
                    var rows = g.Product.Inputs[0];
                    if (!g.Transposed && c2p is null && ReferenceEquals(rows, q))
                    {
                        c2p = g;
                    }
                    else if (g.Transposed && p2c is null && m.KeysTransposed && ReferenceEquals(rows, k))
                    {
                        p2c = g;
                    }
                    else
                    {
                        return null;
                    }
                }
                else if (at.Equals(m.Scores))
                {
                    masks.Add(addend);
                }
                else
                {
                    return null;
                }
            }
        }

        return new ScoreBias(masks, m.FillCondition, m.FillWhenTrue, m.Fill, m.ZeroFilled, c2p, p2c);
    }

    /// <summary>The sorted score terms of a match (see <see cref="Sort"/>).</summary>
    private sealed record ScoreBias(IReadOnlyList<Value> Masks, Value? FillCondition, bool FillWhenTrue, float Fill, bool ZeroFilled,
        AttentionScoreTerms.Gathered? C2p, AttentionScoreTerms.Gathered? P2c);

    /// <summary>
    /// Bidirectional attention of q [B, Hq, S, D] over k [B, Hkv, T, D] / v [B, Hkv, T, Dv] with the score terms <paramref name="bias"/> as one
    /// Attention node (the batched form for B ≠ 1). The masks (broadcastable to [B, Hq, S, T]) and the fill become the mask operand, except at
    /// batch 1 a constant causal mask (the op's causal form) and, for self-attention at any batch, a constant per-head distance bias
    /// (<c>position_bias</c>, <see cref="AttentionScoreTerms.DistanceBias"/>; the batched form measures it within each sequence); the
    /// disentangled terms become the <see cref="DisentangledAttention"/> bias (self-attention, [B·S, H, 2W] rows at batch B). Returns the output as [B, S, Hq, Dv] (<c>Unpermuted</c>) and [B, Hq, S, Dv] (<c>Permuted</c>, a view), or null when the
    /// shapes or the terms do not fit the fused op.
    /// </summary>
    private static (Value Unpermuted, Value Permuted)? Fused(NodeEmitter e, GraphRewriter rewriter, Value q4, Value k4, Value v4, float scale, ScoreBias bias)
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

        // Self-attention (as many keys as queries per sequence): distance biases measure within each sequence, also in the batched form.
        bool self = s == t;
        bool single = batch == Dim.Of(1) && self;
        var masks = new List<Value>();
        (float[] Table, int Range)? distance = null;
        foreach (var term in bias.Masks)
        {
            if (distance is null && self && AttentionScoreTerms.DistanceBias(term, heads, s) is { } table)
            {
                distance = table;
            }
            else
            {
                masks.Add(term);
            }
        }

        if (bias.FillCondition is { } condition)
        {
            masks.Add(FillMask(e, rewriter, condition, bias.FillWhenTrue, bias.Fill));
        }

        var mask = masks.Count == 0 ? null : masks.Aggregate((x, y) => e.Insert(OpRegistry.Get("Add"), Attributes.Empty, x, y));

        // A constant causal mask (keys after the query removed) at batch 1 is the op's causal form, without a mask operand.
        bool causal = mask is not null && single && IsCausal(HeadInvariantSource(mask), s);
        Value? maskOperand = null;
        if (mask is not null && !causal && (maskOperand = MaskOperand(e, mask, batch, s, t)) is null)
        {
            return null;
        }

        var attributes = Attributes.From(("scale", scale), ("causal", causal));
        if (batch != Dim.Of(1))
        {
            attributes = attributes.With(BatchedAttention.RowsAttribute, s).With(BatchedAttention.KeysAttribute, t);
        }

        if (distance is var (positionBias, range))
        {
            attributes = attributes.With("position_bias", positionBias).With("position_bias_range", range);
        }

        List<Value> operands = [Rows(e, q4, batch, s, heads, d), Rows(e, k4, batch, t, kvHeads, d), Rows(e, v4, batch, t, kvHeads, dv)];
        if (maskOperand is not null)
        {
            operands.Add(maskOperand);
        }

        if (bias.C2p is not null || bias.P2c is not null)
        {
            if (!self || causal || distance is not null || heads != kvHeads || DisentangledBias(e, bias.C2p, bias.P2c, batch, heads, s) is not var (relative, index))
            {
                return null;
            }

            attributes = attributes.With(DisentangledAttention.IndexAttribute, index);
            operands.Add(relative);
        }

        Value? keep = null;
        if (bias.ZeroFilled && (bias.FillCondition is null || (keep = RowsWithKeys(e, rewriter, bias.FillCondition, bias.FillWhenTrue, batch, s)) is null))
        {
            return null;
        }

        var y = e.Insert(StandardOps.Attention, attributes, [.. operands]);

        // [B·S, H, Dv] → [B, S, H, Dv] (→ [B, H, S, Dv]).
        var unpermuted = e.ReshapeOuter(y, batch, s, heads, dv);
        if (keep is not null)
        {
            unpermuted = e.Insert(OpRegistry.Get("Mul"), Attributes.Empty, unpermuted, keep);
        }

        return (unpermuted, e.Permute(unpermuted, [0, 2, 1, 3]));
    }

    /// <summary>
    /// The disentangled bias [batch · rows, heads, 2W] of the fused op from the c2p and p2c terms (a missing one contributes zeros) and its column
    /// table (distances −(rows − 1)..rows − 1); null when the terms disagree on the width or the columns or their products are not
    /// [batch · heads, rows, W] (leading axes in batch-major order, as DeBERTa's [B·H, S, W] or [B, H, S, W]).
    /// </summary>
    private static (Value Bias, long[] Index)? DisentangledBias(NodeEmitter e, AttentionScoreTerms.Gathered? c2p, AttentionScoreTerms.Gathered? p2c,
        Dim batch, long heads, long rows)
    {
        if (c2p is not null && p2c is not null && (c2p.Width != p2c.Width || !c2p.Columns.AsSpan().SequenceEqual(p2c.Columns)))
        {
            return null;
        }

        bool fits = true;
        Value? Terms(AttentionScoreTerms.Gathered? g)
        {
            if (g is null)
            {
                return null;
            }

            var product = g.Product.Output;
            var leading = product.Shape.Dims.SkipLast(2).Aggregate(Dim.Of(1), (x, y) => x * y);
            if (product.Shape[-1] != Dim.Of(g.Width) || product.Shape[-2] != Dim.Of(rows)
                || (GraphFacts.IsFullyStatic(product.Shape) && !batch.IsSymbolic ? leading.Fixed != batch.Fixed * heads : leading != batch * Dim.Of(heads))
                || (g.ScaleNode is { } sn && sn.Inputs.Any(i => i.Rank > 3)))
            {
                fits = false;
                return null;
            }

            // [.., heads, rows, W] → [batch · rows, heads, W] (batch 1: [rows, heads, W]), then the term's own scale.
            var r = batch == Dim.Of(1)
                ? e.Permute(e.ReshapeOuter(product, Dim.Of(heads), rows, g.Width), [1, 0, 2])
                : e.ReshapeOuter(e.Permute(e.ReshapeOuter(product, batch, heads, rows, g.Width), [0, 2, 1, 3]), batch * Dim.Of(rows), heads, g.Width);
            if (g.ScaleNode is { } scaleNode)
            {
                bool first = PatternValues.Scalar(scaleNode.Inputs[0]) is null;
                r = first ? e.Insert(scaleNode.Op, scaleNode.Attributes, r, scaleNode.Inputs[1]) : e.Insert(scaleNode.Op, scaleNode.Attributes, scaleNode.Inputs[0], r);
            }

            return r;
        }

        var c = Terms(c2p);
        var p = Terms(p2c);
        if (!fits)
        {
            return null;
        }

        var any = (c ?? p)!;
        var zero = c is null || p is null ? e.Insert(StandardOps.Scale, Attributes.From(("scale", 0f)), any) : null;
        return (e.Insert(StandardOps.Concat, Attributes.From(("axis", 2)), c ?? zero!, p ?? zero!), (c2p ?? p2c)!.Columns);
    }

    /// <summary>
    /// 1 for the query rows that keep at least one key under the fill condition, 0 for rows it removes entirely, as [B or 1, S or 1, 1, 1] to
    /// multiply the output [B, S, H, Dv] by; null when the condition differs by head or does not broadcast to [B, 1, S, T].
    /// </summary>
    private static Value? RowsWithKeys(NodeEmitter e, GraphRewriter rewriter, Value condition, bool fillWhenTrue, Dim batch, long s)
    {
        if (condition.Rank is < 1 or > 4)
        {
            return null;
        }

        var dims = Enumerable.Repeat(Dim.Of(1), 4 - condition.Rank).Concat(condition.Shape.Dims).ToArray();
        if (dims[1] != Dim.Of(1) || (dims[2] != Dim.Of(1) && dims[2] != Dim.Of(s)) || (dims[0] != Dim.Of(1) && dims[0] != batch))
        {
            return null;
        }

        // 1 where the key stays visible, 0 where the fill removes it; a row's maximum is 1 when it keeps a key.
        var visible = FillMask(e, rewriter, condition, !fillWhenTrue, 1f);
        var rowMax = e.Insert(StandardOps.ReduceMax, Attributes.Empty, visible);
        return e.Insert(StandardOps.Reshape, NodeEmitter.ReshapeAttributes(rowMax, dims[0], dims[2].Fixed, 1, 1), rowMax);
    }

    /// <summary>
    /// The mask operand of the fused attention for an additive mask broadcast to scores [B, H, S, T]: a key bias [B·T] when the mask only
    /// varies by batch entry and key, the [S, T] mask at batch 1, or a per-sequence mask [B, 1, S, T] as the batched form's [B·S, T] (each
    /// row the keys of its own sequence, <see cref="BatchedAttention.HasSequenceMask"/>); null when the mask has another shape.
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

        if (dims[2] != Dim.Of(s))
        {
            return null;
        }

        if (dims[0] == batch)
        {
            return e.ReshapeOuter(mask, batch * Dim.Of(s), t);
        }

        // One [S, T] mask for every sequence of a fixed batch: repeated per sequence (a constant folds).
        if (dims[0] != Dim.Of(1) || batch.IsSymbolic)
        {
            return null;
        }

        var repeated = e.Insert(StandardOps.Expand, Attributes.From(("shape", new[] { batch.Fixed, s, t })), e.ReshapeOuter(mask, Dim.Of(1), s, t));
        return e.ReshapeOuter(repeated, batch * Dim.Of(s), t);
    }

    /// <summary>
    /// The additive mask of a masked_fill <c>Where(cond, fill, scores)</c>: <paramref name="fill"/> where the condition is
    /// <paramref name="fillWhenTrue"/>, 0 elsewhere, in the condition's shape — a constant when the condition is one, else a <c>Where</c> node.
    /// </summary>
    private static Value FillMask(NodeEmitter e, GraphRewriter rewriter, Value condition, bool fillWhenTrue, float fill)
    {
        if (HostTensor.Of(condition) is { } c && (HostTensor.IsFloatLike(c.Type) || c.Type == DataType.I32))
        {
            var values = new float[c.Elements];
            for (long i = 0; i < values.Length; i++)
            {
                bool set = c.Type == DataType.I32 ? BitConverter.ToInt32(c.Data, (int)(i * 4)) != 0 : c.ReadFloat(i) != 0;
                values[i] = set == fillWhenTrue ? fill : 0f;
            }

            return rewriter.NewConstant(condition.Name + ".mask", DataType.F32, condition.Shape, WeightValues.ToBytes(values));
        }

        var fillValue = rewriter.NewConstant("mask_fill", DataType.F32, new Shape(1), WeightValues.ToBytes([fill]));
        var zero = rewriter.NewConstant("mask_zero", DataType.F32, new Shape(1), WeightValues.ToBytes([0f]));
        return fillWhenTrue ? e.Insert(StandardOps.Where, Attributes.Empty, condition, fillValue, zero) : e.Insert(StandardOps.Where, Attributes.Empty, condition, zero, fillValue);
    }

    /// <summary>
    /// Whether <paramref name="mask"/> is a constant [.., S, S] mask (leading axes 1) that is 0 on and below the diagonal and at most
    /// <see cref="MaskedFill"/> above it.
    /// </summary>
    private static bool IsCausal(Value mask, long s)
    {
        if (HostTensor.Of(mask) is not { } t || !HostTensor.IsFloatLike(t.Type) || t.Elements != s * s || mask.Rank < 2
            || mask.Shape[-1] != Dim.Of(s) || mask.Shape[-2] != Dim.Of(s))
        {
            return false;
        }

        for (long i = 0; i < s; i++)
        {
            for (long j = 0; j < s; j++)
            {
                float value = t.ReadFloat((i * s) + j);
                if (j <= i ? value != 0 : !(value <= MaskedFill))
                {
                    return false;
                }
            }
        }

        return true;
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
