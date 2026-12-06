using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

internal sealed partial class DecoderGraphBuilder
{
    /// <summary>Per-token value embeddings [vocab, KvH·D] that layers with <c>attention.value_embedding_gate.weight</c> add to their values.</summary>
    private const string ValueEmbeddingWeight = "value_embedding.weight";

    /// <summary>
    /// Emits the attention block of one layer pass. With <paramref name="rowSpans"/> the layer attends within packed sequences
    /// (keys and values stay in <paramref name="packedKv"/>, keyed by cache slot); otherwise it reads and writes the KV cache of its slot.
    /// <paramref name="embeddings"/> are the model's input embeddings, which the value residual (<c>attention.value_residual.weight</c>) mixes in.
    /// </summary>
    private Value Attention(GraphBuilder b, Value h, string p, LayerSlot slot, Value positions, Value? freqFactors, Value? rowSpans,
        Dictionary<int, (Value K, Value V)> packedKv, Value? embeddings)
    {
        int il = slot.Layer;
        int headDim = _hp.HeadDimOf(il);
        int heads = _hp.HeadsOf(il);
        var rotate = RotationOf(b, il, positions, freqFactors);

        var q = ClipQkv(b, ProjectSets(b, h, p, "attention.q"));
        q = SplitHeads(b, q, b.TryWeight(p + "attention.q_norm.weight"), b.TryWeight(p + "attention.q_norm.bias"), il, heads, headDim, rotate);
        if (_hp.TemperatureOn(il))
        {
            q = b.Mul(q, AttentionTemperature.Build(b, positions, _hp.TemperatureScale, _hp.TemperatureLength, _hp.TemperatureOffset, _hp.TemperaturePower), $"{p}q_tempered");
        }

        int sourceSlot = slot.Slot - il + _hp.KvSourceOf(il);
        Value? ownValues = null;
        if (sourceSlot == slot.Slot)
        {
            // A shared-KV drafter's layers attend keys and values its target computed (graph inputs), not projections of their own.
            var (k, v) = _suppliedKv is { } supplied ? supplied[slot.Slot] : ProjectKeyValue(b, h, ValueInput(b, h, p, embeddings), p, il, rotate);
            ownValues = v;
            if (rowSpans is null)
            {
                _kvExportValues?.TryAdd(il, (k, v));
            }

            if (rowSpans is not null)
            {
                packedKv[slot.Slot] = (k, v);
            }
            else if (_keyIndexer is not null && _keyIndexer.Options.IsSparse(il))
            {
                // Key-indexer layers attend NVFP4 keys and values; the indexer keeps key head 0 (rounded and raw) in a cache of its own.
                var (attendedK, attendedV) = _keyIndexer.AttendedKeyValues(b, k, v, p);
                b.CacheWrite(b.State(_kCache[slot.Slot]!), attendedK);
                b.CacheWrite(b.State(_vCache[slot.Slot]!), attendedV);
                if (_keyIndexerCache[slot.Slot] is { } keyCache)
                {
                    _keyIndexer.WriteKeys(b, keyCache, k, attendedK);
                }
            }
            else
            {
                b.CacheWrite(b.State(_kCache[slot.Slot]!), k);
                b.CacheWrite(b.State(_vCache[slot.Slot]!), v);
            }
        }

        if (rowSpans is not null)
        {
            // Packed sequences: causal within each sequence unless the model is bidirectional (then a sliding window is symmetric).
            var (packedK, packedV) = packedKv[sourceSlot];
            if (_contactTaps is { } taps)
            {
                // The contact graph: the client computes the attention maps from the layer's queries and keys.
                if (_hp.Causal || _hp.Windowed(il) || _hp.SoftCap > 0 || _hp.AlibiSlopes(heads) is not null || _hp.KvHeadsOf(il) != heads)
                {
                    throw new NotSupportedException("decoder: the contact head needs plain bidirectional attention with a key / value head per query head.");
                }

                taps.Add(ContactPredictionHead.Tap(b, q, packedK, _hp.AttnScaleOf(il), heads, headDim));
                _contactChannels += heads;
            }

            var packed = PackedSequences.Attention(b, q, packedK, packedV, rowSpans, _hp.AttnScaleOf(il), _hp.Causal, _hp.SoftCap, $"{p}attn", _hp.AlibiSlopes(heads),
                _hp.Windowed(il) ? _hp.Window : 0);
            return AttentionOutput(b, ExclusiveAttention(b, packed, ownValues, p, heads), h, p, heads, _hp.ValueDimOf(il));
        }

        var selection = _blockIndexerCache[slot.Slot] is { } indexerKeys ? _blockIndexer!.Select(b, h, p, indexerKeys, rotate)
            : _keyIndexerCache[slot.Slot] is { } selectionKeys
                ? _keyIndexer!.Select(b, q, selectionKeys, ref _keyIndexerPool, _keyIndexer.Options.SelectsPool(il), _keyIndexerPooled, p)
                : null;
        var attention = ExclusiveAttention(b, CachedAttention(b, q, p, il, sourceSlot, selection), ownValues, p, heads);
        return AttentionOutput(b, attention, h, p, heads, _hp.ValueDimOf(il));
    }

    /// <summary>
    /// The input of the value projection: the normed layer input, or with a value residual weight λ (Ricursive) its interpolation
    /// x0 + (h − x0)·sigmoid(λ) towards the model's input embeddings x0.
    /// </summary>
    private static Value ValueInput(GraphBuilder b, Value h, string p, Value? embeddings)
    {
        if (b.TryWeight(p + "attention.value_residual.weight") is not { } lambda)
        {
            return h;
        }

        var x0 = embeddings ?? throw new InvalidOperationException($"{p}attention.value_residual needs the input embeddings.");
        return b.Add(x0, b.Mul(b.Sub(h, x0), b.Sigmoid(lambda)), $"{p}value_input");
    }

    /// <summary>
    /// Exclusive self attention (XSA, Limite): with <c>attention.exclusive.weight</c> α [heads] each head's output y loses α times its component
    /// along the token's own value direction, y − α·(y·v̂)·v̂ with v̂ = v / max(‖v‖, <c>attention.exclusive_eps</c>) of the head's key-value group.
    /// </summary>
    private Value ExclusiveAttention(GraphBuilder b, Value attention, Value? ownValues, string p, int heads)
    {
        if (b.TryWeight(p + "attention.exclusive.weight") is not { } alpha)
        {
            return attention;
        }

        var v = ownValues ?? throw new InvalidOperationException($"{p}attention.exclusive needs the layer's own values (no KV sharing).");
        int kvHeads = checked((int)v.Shape[1].Fixed);
        int dim = checked((int)v.Shape[2].Fixed);
        int group = heads / kvHeads;
        float minSquare = _hp.ExclusiveAttentionEps * _hp.ExclusiveAttentionEps;
        var squares = b.Emit1("Clip", [b.Unary("ReduceSum", b.Mul(v, v))], Attributes.From(("min", minSquare), ("max", float.MaxValue)));
        var direction = b.Reshape(b.Binary("Div", v, b.Unary("Sqrt", squares)), 0, kvHeads, 1, dim);
        var y = b.Reshape(attention, 0, kvHeads, group, dim);
        var projection = b.Mul(b.Unary("ReduceSum", b.Mul(y, direction)), b.Reshape(alpha, kvHeads, group, 1));
        return b.Reshape(b.Sub(y, b.Mul(direction, projection), $"{p}attn_exclusive"), 0, heads, dim);
    }

    /// <summary>Clamps a q/k/v projection to ±<c>attention.clip_qkv</c> (OLMo 1) when the model asks for it.</summary>
    private Value ClipQkv(GraphBuilder b, Value projection)
        => _hp.ClipQkv > 0 ? b.Emit1("Clip", [projection], Attributes.From(("min", -_hp.ClipQkv), ("max", _hp.ClipQkv))) : projection;

    /// <summary>Returns the rotary embedding to apply to q and k of a layer (identity for NoPE layers).</summary>
    private Func<Value, Value> RotationOf(GraphBuilder b, int il, Value positions, Value? freqFactors)
    {
        bool sliding = _hp.Sliding(il);
        if (!_hp.RopeOn(il))
        {
            return t => t;
        }

        int ropeDims = sliding ? _hp.RopeLocalDims : _hp.RopeDims;
        var rope = Attributes.From(("dims", ropeDims), ("base", sliding ? _hp.RopeLocalBase : _hp.RopeBase), ("style", _hp.RopeStyle));
        if (_hp.RopeSections.Length > 0 && positions.Rank == 2 && positions.Shape[-1].Fixed == DecoderHyperParameters.MRopeAxes)
        {
            // M-RoPE over (time, row, column, extra); the packed-sequence graphs carry one position axis (text: every axis equal, plain RoPE).
            rope = rope.With("sections", _hp.RopeSections).With("interleaved", _hp.RopeSectionsInterleaved);
            if (_hp.RopeSectionsPerElement)
            {
                rope = rope.With("sections_per_element", true);
            }
        }

        bool scaled = !sliding || _hp.RopeLocalFreqFactors;
        if (scaled && _hp.RopeAttentionScale != 1f)
        {
            rope = rope.With("attn_factor", _hp.RopeAttentionScale);
        }

        return t => b.Emit1("Rope", freqFactors is { } ff && scaled ? [t, positions, ff] : [t, positions], rope);
    }

    /// <summary>
    /// Splits a projection into heads, applies the q/k norm and the rotary embedding (norm first, or rotation first when the model
    /// norms after rope). The norm weight covers either the whole projection (heads · head dimension entries in one axis, applied before the
    /// split), one head (head dimension entries, applied after it) or every head separately ([heads, head dimension], Chameleon); without a
    /// weight an unweighted norm is applied when the model asks for one. <paramref name="normBias"/> (layer norm only) has the weight's shape.
    /// </summary>
    private Value SplitHeads(GraphBuilder b, Value projection, Value? normWeight, Value? normBias, int il, int heads, int headDim, Func<Value, Value> rotate)
    {
        var x = projection;
        if (normWeight is { } wholeNorm && wholeNorm.Shape.Rank == 1 && wholeNorm.Shape.Elements() == (long)heads * headDim && wholeNorm.Shape[0].Fixed != headDim)
        {
            // Full-width q/k norm (OLMo 2: RMS; ESM C: a layer norm with attention.qk_norm_type "layer").
            x = _hp.QkNormType == "layer" ? QkNorm(b, x, wholeNorm, normBias) : b.RmsNorm(x, wholeNorm, _hp.QkNormEps);
        }

        x = b.Reshape(x, 0, heads, headDim);
        if (_hp.QkNormAfterRope)
        {
            return NormHead(b, rotate(x), normWeight, normBias, il, headDim);
        }

        return rotate(NormHead(b, x, normWeight, normBias, il, headDim));
    }

    // The per-head part of the q/k norm: a head-sized weight, a [heads, head dimension] weight with one gain (and bias) per head, a [heads, 1]
    // gain per head after an unweighted norm (Talkie), or an unweighted norm when the model asks for one and has no weight.
    private Value NormHead(GraphBuilder b, Value x, Value? normWeight, Value? normBias, int il, int headDim)
    {
        if (normWeight is { } headNorm && headNorm.Shape.Rank == 1 && headNorm.Shape[0].Fixed == headDim)
        {
            return QkNorm(b, x, headNorm, normBias);
        }

        if (normWeight is { } perHead && perHead.Shape.Rank == 2 && perHead.Shape[1].Fixed == headDim)
        {
            var scaled = b.Mul(QkNorm(b, x, null, null), perHead);
            return normBias is null ? scaled : b.Add(scaled, normBias);
        }

        if (normWeight is { } headGain && headGain.Shape.Rank == 2 && headGain.Shape[1].Fixed == 1)
        {
            return b.Mul(QkNorm(b, x, null, null), headGain);
        }

        return normWeight is null && _hp.QkNormUnweightedOn(il) ? QkNorm(b, x, null, null) : x;
    }

    // One q/k norm over the head dimension: RMS norm, or a mean-centred layer norm when attention.qk_norm_type is "layer". With
    // attention.qk_norm_groups = G the RMS norm runs over G equal parts of each head separately (SenseNova-U1's temporal and spatial halves),
    // the weight still covering the whole head.
    private Value QkNorm(GraphBuilder b, Value x, Value? weight, Value? bias)
    {
        if (_hp.QkNormType != "layer" && _hp.QkNormGroups > 1)
        {
            int heads = checked((int)x.Shape[1].Fixed);
            int headDim = checked((int)x.Shape[2].Fixed);
            var parts = b.RmsNorm(b.Reshape(x, 0, heads * _hp.QkNormGroups, headDim / _hp.QkNormGroups), null, _hp.QkNormEps);
            var normed = b.Reshape(parts, 0, heads, headDim);
            return weight is null ? normed : b.Mul(normed, weight);
        }

        if (_hp.QkNormType != "layer")
        {
            return b.RmsNorm(x, weight, _hp.QkNormEps);
        }

        List<Value> operands = weight is null ? [x] : bias is null ? [x, weight] : [x, weight, bias];
        return b.Emit1("LayerNorm", operands, Attributes.From(("eps", _hp.QkNormEps)));
    }

    /// <summary>Projects the layer input to rotated keys and values (k = v layers reuse the key projection for values).</summary>
    private (Value K, Value V) ProjectKeyValue(GraphBuilder b, Value h, Value valueInput, string p, int il, Func<Value, Value> rotate)
    {
        int headDim = _hp.HeadDimOf(il);
        int kvHeads = _hp.KvHeadsOf(il);
        var keyProjection = ClipQkv(b, ProjectSets(b, h, p, "attention.k"));
        string valueExperts = p + "attention.value_experts.";
        var valueProjection = ValueExperts.IsPresent(b, valueExperts)
            ? ValueExperts.Build(b, valueInput, valueExperts, _hp.ValueExperts ?? throw new InvalidDataException($"{valueExperts}weight needs attention.value_experts.count."))
            : b.HasWeight(p + "attention.v.weight") ? ClipQkv(b, ProjectSets(b, valueInput, p, "attention.v")) : keyProjection;
        var v = b.Reshape(valueProjection, 0, kvHeads, _hp.ValueDimOf(il));
        if (b.TryWeight(p + "attention.value_embedding_gate.weight") is not null)
        {
            // Value embeddings (Limite): v += value_embedding[token] · sigmoid(gate(h)), one gate per key-value head.
            var table = _valueEmbeddings ?? throw new InvalidOperationException($"{p}attention.value_embedding_gate needs token inputs.");
            var gate = b.Reshape(b.Sigmoid(b.Linear(h, p + "attention.value_embedding_gate.weight")), 0, kvHeads, 1);
            v = b.Add(v, b.Mul(b.Reshape(table, 0, kvHeads, _hp.ValueDimOf(il)), gate), $"{p}v_embedded");
        }

        if (_hp.VNorm)
        {
            v = b.RmsNorm(v, null, _hp.Eps);
        }

        var k = SplitHeads(b, keyProjection, b.TryWeight(p + "attention.k_norm.weight"), b.TryWeight(p + "attention.k_norm.bias"), il, kvHeads, headDim, rotate);
        return (k, v);
    }

    /// <summary>
    /// Attention of the queries against the KV cache of <paramref name="cacheSlot"/>, honouring window, soft cap and sinks; with
    /// <paramref name="selection"/> (i32 [T, Hs, K]) only the selected key positions are attended.
    /// </summary>
    private Value CachedAttention(GraphBuilder b, Value q, string p, int il, int cacheSlot, Value? selection)
    {
        // Layers after the prune point see only the pruned rows, which start at their own offset (#1317).
        string offset = _pruned ? WellKnown.PrunedPastScalar : WellKnown.PastScalar;
        var attrs = new List<(string, object)> { ("scale", _hp.AttnScaleOf(il)), ("offset", offset) };
        if (_hp.Windowed(il))
        {
            attrs.Add(("window", _hp.Window));
        }

        if (_hp.Chunked(il))
        {
            attrs.Add(("chunk", _hp.ChunkSize));
        }

        if (_hp.SoftCap > 0)
        {
            attrs.Add(("softcap", _hp.SoftCap));
        }

        if (_hp.AlibiSlopes(_hp.HeadsOf(il)) is { } slopes)
        {
            attrs.Add(("alibi_slopes", slopes));
        }

        b.RuntimeScalar(offset);
        Value[] attnIn = b.TryWeight(p + "attention.sinks") is { } sinks
            ? [q, b.State(_kCache[cacheSlot]!), b.State(_vCache[cacheSlot]!), sinks]
            : [q, b.State(_kCache[cacheSlot]!), b.State(_vCache[cacheSlot]!)];
        if (attnIn.Length > 3)
        {
            attrs.Add(("sinks", true));
        }

        if (selection is not null)
        {
            attnIn = [.. attnIn, selection];
            attrs.Add(("selection", true));
        }

        if (_lookaheadInput && selection is null && !_hp.Chunked(il) && (!_lookaheadSlidingOnly || _hp.Windowed(il)))
        {
            // Rows of one image attend to each other (Gemma 3; Gemma 4 in its sliding-window layers only): the rows of an image span see the
            // rest of their span.
            // The layers that compute only the pruned rows take those rows' entries (#1326): each run's pruned rows are a suffix of the run, so a
            // row's entry still reaches only pruned rows of its run.
            Value look = _pruned
                ? _prunedLookahead ??= b.Input("attention_lookahead_pruned", InputRole.PrunedAttentionLookahead, DataType.I32,
                    new Shape(Dim.Sym(WellKnown.PrunedLookaheadSymbol)))
                : _lookahead ??= b.Input("attention_lookahead", InputRole.AttentionLookahead, DataType.I32, new Shape(Dim.Sym(WellKnown.LookaheadSymbol)));
            attnIn = [.. attnIn, look];
            attrs.Add(("lookahead", true));
            if (_lookaheadBlock && _hp.Windowed(il))
            {
                attrs.Add(("lookahead_block", true));   // a block longer than the window still sees itself whole (PaliGemma 2's prefix)
            }
        }

        return b.Emit1("CachedAttention", attnIn, Attributes.From([.. attrs]), $"{p}attn");
    }

    /// <summary>
    /// Applies the optional value scale and output gate to the attention output and projects it. The gate is a projection of the layer input
    /// through the sigmoid (default) or softplus; a gate as wide as the head count has one scalar per head, a wider one a scalar per channel;
    /// an optional <c>attention.gate.bias</c> is added before the activation (one entry per head is shared by the head's channels).
    /// </summary>
    private Value AttentionOutput(GraphBuilder b, Value attention, Value layerInput, string p, int heads, int valueDim)
    {
        var scaled = _hp.ValueScale != 1f ? b.Scale(attention, _hp.ValueScale, 0f) : attention;
        if (_hp.AttentionHeadNorm)
        {
            scaled = b.RmsNorm(b.Reshape(scaled, 0, heads, valueDim), null, _hp.Eps);   // weight-less norm of every head's output (Muse Spark)
        }

        if (b.HasWeight(p + "attention.gate.weight"))
        {
            bool perHead = b.Weight(p + "attention.gate.weight").Shape[0].Fixed == heads;
            var projection = perHead ? b.Reshape(b.Linear(layerInput, p + "attention.gate.weight"), 0, heads, 1)
                : b.Reshape(b.Linear(layerInput, p + "attention.gate.weight"), 0, heads, valueDim);
            if (b.TryWeight(p + "attention.gate.bias") is { } gateBias)
            {
                // A bias with one entry per head (Beam) is shared by the head's channels.
                projection = b.Add(projection, gateBias.Shape[0].Fixed == heads ? b.Reshape(gateBias, heads, 1) : b.Reshape(gateBias, heads, perHead ? 1 : valueDim));
            }

            scaled = b.Mul(scaled, _hp.GateActivation == "softplus" ? SoftplusGate(b, projection) : b.Sigmoid(projection));
        }

        var flat = b.Reshape(scaled, 0, heads * valueDim);
        return ProjectSets(b, SubNorm(b, flat, p + "attention.sub_norm.weight"), p, "attention.o", $"{p}attn_out");
    }

    // softplus(β·x)/β with β = attention.gate_softplus_beta (K2-Horizon: ln 2, i.e. log2(1 + 2^x)); plain softplus for β = 1.
    private Value SoftplusGate(GraphBuilder b, Value projection)
    {
        float beta = _hp.GateSoftplusBeta;
        return beta == 1f ? b.Softplus(projection) : b.Scale(b.Softplus(b.Scale(projection, beta)), 1f / beta);
    }
}
