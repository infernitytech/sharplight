using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// The span head of GLiNER zero-shot entity extraction models (<see cref="WellKnown.ExtractEntitiesGraph"/>, span mode "markerV0") on the final
/// hidden states of the encoder: the optional projection to the head width D (<c>gliner.projection.{weight,bias}</c>), the word rows (first token
/// of each text word) and the entity type rows gathered by the row tables, an optional bidirectional LSTM over the words
/// (<c>gliner.rnn.{weight_ih,weight_hh,bias_ih,bias_hh}</c> and their <c>_reverse</c> forms, D / 2 per direction), span representations
/// <c>out(relu(start(w[first]) ‖ end(w[last])))</c> and the type representations <c>prompt(t)</c>, where every MLP is
/// <c>{name}.in</c> [4D, ·] → ReLU → <c>{name}.out</c> [D, 4D] (weights <c>gliner.span.start</c>, <c>gliner.span.end</c>, <c>gliner.span.out</c>,
/// <c>gliner.prompt</c>); the logits are the dot products of every span with every type of its sequence ([32 · G, <see cref="TypeCapacity"/>]:
/// the spans come in groups of <see cref="WellKnown.EntityGroupRows"/> of one sequence, so one batched product per group meets them with that
/// sequence's types). Several sequences share a pass; the LSTM runs per sequence (the <c>Lstm</c> op's spans input).
/// <para>Span mode "token_level" (GLiNER's <c>UniEncoderTokenModel</c> with its <c>Scorer</c>) has no span input: the word rows w (after the
/// projection and LSTM) and the raw type rows t give <c>[p0 ‖ p1] = token(w)</c>, <c>[l0 ‖ l1] = label(t)</c> ([·, 2D] each,
/// <c>gliner.scorer.token</c> / <c>gliner.scorer.label</c>) and, for every word and type, <c>out(relu(in([p0 ‖ l0 ‖ p1 ⊙ l1])))</c> → 3 logits
/// (start, end, inside). The first output layer [4D, 3D] is stored as its three column blocks (<c>gliner.scorer.in.token</c>, <c>.label</c>,
/// <c>.pair</c> [4D, D] each, bias with the token block; <c>gliner.scorer.out</c> [3, 4D]), so the token and type blocks run once per word / type
/// and only the pair block per (word, type). The words are scored in groups of <see cref="WellKnown.EntityGroupRows"/> of one sequence. Output
/// [32 · G, 3 · <see cref="TypeCapacity"/>]: type-major, then start / end / inside.</para>
/// <para>Bi-encoders (<see cref="CanonicalKeys.GlinerLabelsPrefix"/> keys, gliner's <c>BiEncoderSpanModel</c>) read the text alone and take the
/// type representations as the input <see cref="WellKnown.EntityTypeEmbeddingsInput"/>, computed by <see cref="WellKnown.EncodeEntityTypesGraph"/>:
/// the label encoder (canonical <c>encoder</c> weights below <c>gliner.labels.</c>) over each type, the mean of its rows, the optional
/// <c>gliner.label_projection.{weight,bias}</c> [D, H_labels] (gliner applies it before the mean; it is affine, so the result is the same) and
/// <c>prompt</c>. Like gliner, bi-encoders run no LSTM over the words (gliner builds it, its weights are in the checkpoints, but
/// <c>BaseBiEncoderModel</c> never calls it).</para>
/// </summary>
internal static class GlinerSpanHead
{
    /// <summary>Entity types per pass (the fixed length of the type row input; a request with fewer types pads it).</summary>
    public const int TypeCapacity = 64;

    /// <summary>Marks the source <see cref="LabelEncoderSource"/> builds: <see cref="EncoderAdapter"/> builds only <see cref="WellKnown.EncodeEntityTypesGraph"/>.</summary>
    internal const string LabelEncoderMarker = "gliner.label_encoder_part";

    /// <summary>Whether the model has a GLiNER head.</summary>
    public static bool IsPresent(ModelSource src) => src.Has(CanonicalKeys.GlinerSpanMode);

    /// <summary>Whether the model is a GLiNER bi-encoder (a label encoder below <see cref="CanonicalKeys.GlinerLabelsPrefix"/>).</summary>
    public static bool IsBiEncoder(ModelSource src) => IsPresent(src) && src.Has(CanonicalKeys.GlinerLabelsPrefix + "encoder.layer_count");

    /// <summary>Whether <paramref name="src"/> is the label encoder part <see cref="LabelEncoderSource"/> made.</summary>
    public static bool IsLabelEncoderPart(ModelSource src) => src.Get(LabelEncoderMarker, false);

    /// <summary>
    /// The label encoder of a bi-encoder as an <c>encoder</c> source of its own: the metadata below <see cref="CanonicalKeys.GlinerLabelsPrefix"/>
    /// unprefixed, the weights below <c>gliner.labels.</c> under their canonical names (keeping their prefixed <see cref="WeightInfo.Name"/>),
    /// plus the head weights the type graph ends with (<c>gliner.label_projection.*</c>, <c>gliner.prompt.*</c>).
    /// </summary>
    public static ModelSource LabelEncoderSource(ModelSource src)
    {
        string prefix = CanonicalKeys.GlinerLabelsPrefix;
        var metadata = src.Metadata.Where(kv => kv.Key.StartsWith(prefix, StringComparison.Ordinal))
            .ToDictionary(kv => kv.Key[prefix.Length..], kv => kv.Value, StringComparer.Ordinal);
        metadata[CanonicalKeys.Architecture] = "encoder";
        metadata[CanonicalKeys.Name] = src.Get(CanonicalKeys.Name, "gliner") + " (labels)";
        metadata[LabelEncoderMarker] = true;
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        foreach (var (name, weight) in src.Weights)
        {
            if (name.StartsWith(prefix, StringComparison.Ordinal))
            {
                weights[name[prefix.Length..]] = weight;
            }
            else if (name.StartsWith("gliner.label_projection.", StringComparison.Ordinal) || name.StartsWith("gliner.prompt.", StringComparison.Ordinal))
            {
                weights[name] = weight;
            }
        }

        return new ModelSource { Format = src.Format, Architecture = "encoder", Metadata = metadata, Weights = weights, Path = src.Path };
    }

    /// <summary>
    /// Emits <see cref="WellKnown.EmbeddingsOutput"/> of <see cref="WellKnown.EncodeEntityTypesGraph"/> from the label encoder's final hidden
    /// states <paramref name="hidden"/> [T, H_labels]: per sequence the mean row, the label projection and the prompt MLP.
    /// </summary>
    public static void LabelOutput(GraphBuilder b, Value hidden, Value sequenceSpans)
    {
        using var _ = b.Group("gliner");
        var pooled = PackedSequences.Pool(b, hidden, sequenceSpans, "mean", "type_mean");                                    // [S, H_labels]
        if (b.HasWeight("gliner.label_projection.weight"))
        {
            pooled = b.Linear(pooled, "gliner.label_projection.weight", "gliner.label_projection.bias", "type_proj");         // [S, D]
        }

        b.Output(WellKnown.EmbeddingsOutput, Mlp(b, pooled, "gliner.prompt"));
    }

    /// <summary>
    /// Declares the row tables and emits <see cref="WellKnown.LogitsOutput"/> [<see cref="WellKnown.EntityGroupRows"/> · G, C] from the final
    /// hidden states <paramref name="hidden"/> [T, H] of the packed sequences.
    /// </summary>
    /// <exception cref="NotSupportedException">The span mode is not "markerV0" or "token_level".</exception>
    public static void Output(GraphBuilder b, ModelSource src, Value hidden)
    {
        string mode = src.Get<string>(CanonicalKeys.GlinerSpanMode);
        if (mode is not ("markerV0" or TokenLevel))
        {
            throw new NotSupportedException($"GLiNER span mode '{mode}' is not supported (markerV0, token_level).");
        }

        using var _ = b.Group("gliner");
        bool bi = IsBiEncoder(src);
        var words = b.Input(WellKnown.EntityWordRowsInput, InputRole.Other, DataType.I32, new Shape(Dim.Sym(WellKnown.EntityWordSymbol)));
        if (bi && mode == TokenLevel)
        {
            throw new NotSupportedException("GLiNER bi-encoders with span mode 'token_level' are not supported.");
        }

        var sequences = Dim.Sym(WellKnown.SequenceSymbol);
        var groups = Dim.Sym(WellKnown.EntityGroupSymbol);
        var types = bi
            ? b.Input(WellKnown.EntityTypeEmbeddingsInput, InputRole.Other, DataType.F32, new Shape(TypeCapacity, b.Weight("gliner.prompt.out.weight").Shape[0].Fixed))
            : b.Input(WellKnown.EntityTypeRowsInput, InputRole.Other, DataType.I32, new Shape(sequences * TypeCapacity));
        var h = b.HasWeight("gliner.projection.weight") ? b.Linear(hidden, "gliner.projection.weight", "gliner.projection.bias", "gliner_proj") : hidden;
        var w = b.Gather(h, words, "word_rows");                                                                               // [W, D]
        if (!bi && b.HasWeight("gliner.rnn.weight_ih"))
        {
            // One recurrence per sequence: the words of all sequences are packed one after the other.
            var wordSpans = b.Input(WellKnown.EntityWordSpansInput, InputRole.Other, DataType.I32, new Shape(sequences, 2));
            w = b.Concat(1, Lstm(b, w, wordSpans, "gliner.rnn.", "", reverse: false), Lstm(b, w, wordSpans, "gliner.rnn.", "_reverse", reverse: true));
        }

        var groupSequences = bi ? null : b.Input(WellKnown.EntityGroupSequencesInput, InputRole.Other, DataType.I32, new Shape(groups));
        if (mode == TokenLevel)
        {
            var groupWords = b.Input(WellKnown.EntityGroupWordsInput, InputRole.Other, DataType.I32, new Shape(groups * WellKnown.EntityGroupRows));
            b.Output(WellKnown.LogitsOutput, TokenScores(b, b.Gather(w, groupWords, "group_words"), b.Gather(h, types, "type_rows"), groupSequences!));
            return;
        }

        var spans = b.Input(WellKnown.EntitySpansInput, InputRole.Other, DataType.I32, new Shape(groups * WellKnown.EntityGroupRows, 2));
        var first = b.Reshape(b.Contiguous(b.Slice(spans, 1, 0, 1)), 0);
        var last = b.Reshape(b.Contiguous(b.Slice(spans, 1, 1, 1)), 0);
        var start = b.Gather(Mlp(b, w, "gliner.span.start"), first, "span_start");                                            // [32G, D]
        var end = b.Gather(Mlp(b, w, "gliner.span.end"), last, "span_end");                                                   // [32G, D]
        var span = Mlp(b, b.Unary("Relu", b.Concat(1, start, end)), "gliner.span.out");                                       // [32G, D]
        if (bi)
        {
            b.Output(WellKnown.LogitsOutput, b.Emit1("BatchMatMul", [span, types], Attributes.From(("trans_b", true)), "entity_logits"));
            return;
        }

        long d = span.Shape[1].Fixed;
        var prompt = PerGroup(b, Mlp(b, b.Gather(h, types, "type_rows"), "gliner.prompt"), groupSequences!, "group_prompt");   // [G, C, D]
        var grouped = OuterReshape(b, span, groups, WellKnown.EntityGroupRows, d);                                             // [G, 32, D]
        var logits = b.Emit1("BatchMatMul", [grouped, prompt], Attributes.From(("trans_b", true)), "entity_logits");          // [G, 32, C]
        b.Output(WellKnown.LogitsOutput, OuterReshape(b, logits, groups * WellKnown.EntityGroupRows, TypeCapacity));
    }

    /// <summary>The span mode of token-level models (scores per word: start, end, inside).</summary>
    public const string TokenLevel = "token_level";

    // The rows [C · B, X] of every sequence's types, per group: [G, C, X] (group g reads the types of sequence groupSequences[g]).
    private static Value PerGroup(GraphBuilder b, Value perSequence, Value groupSequences, string name)
    {
        long x = perSequence.Shape[1].Fixed;
        var rows = OuterReshape(b, perSequence, Dim.Sym(WellKnown.SequenceSymbol), TypeCapacity * x);                         // [B, C·X]
        return b.Reshape(b.Gather(rows, groupSequences, name), 0, TypeCapacity, x);
    }

    // Reshape to [outer, inner...] where the outer dimension is a different symbolic expression than the input's.
    private static Value OuterReshape(GraphBuilder b, Value x, Dim outer, params long[] inner)
        => b.Emit1("Reshape", [x], Attributes.From(("shape", (long[])[0, .. inner]), ("outer_symbol", outer.Expression.ToString())));

    // GLiNER's Scorer on the grouped words w [32G, D] and the types t [C · B, D] → [32G, 3C] (type-major, then start / end / inside); every
    // group of 32 words is scored against the types of its sequence.
    private static Value TokenScores(GraphBuilder b, Value w, Value t, Value groupSequences)
    {
        long d = b.Weight("gliner.scorer.in.pair.weight").Shape[1].Fixed;
        var groups = Dim.Sym(WellKnown.EntityGroupSymbol);
        const int rows = WellKnown.EntityGroupRows;
        var p = b.Linear(w, "gliner.scorer.token.weight", "gliner.scorer.token.bias");                                          // [32G, 2D]
        var l = b.Linear(t, "gliner.scorer.label.weight", "gliner.scorer.label.bias");                                          // [CB, 2D]
        var p0 = b.Contiguous(b.Slice(p, 1, 0, d));
        var p1 = b.Contiguous(b.Slice(p, 1, d, d));
        var l0 = b.Contiguous(b.Slice(l, 1, 0, d));
        var l1 = b.Contiguous(b.Slice(l, 1, d, d));
        var tokenPart = b.Linear(p0, "gliner.scorer.in.token.weight", "gliner.scorer.in.bias");                                // [32G, 4D]
        long width = tokenPart.Shape[-1].Fixed;
        var labelPart = PerGroup(b, b.MatMul(l0, b.Weight("gliner.scorer.in.label.weight")), groupSequences, "group_label");  // [G, C, 4D]
        var labels = PerGroup(b, l1, groupSequences, "group_types");                                                             // [G, C, D]
        var pair = b.Mul(OuterReshape(b, p1, groups, rows, 1, d), b.Reshape(labels, 0, 1, TypeCapacity, d), "pair");             // [G, 32, C, D]
        var hidden = b.MatMul(pair, b.Weight("gliner.scorer.in.pair.weight"));                                                  // [G, 32, C, 4D]
        hidden = b.Add(b.Add(hidden, OuterReshape(b, tokenPart, groups, rows, 1, width)), b.Reshape(labelPart, 0, 1, TypeCapacity, width));
        var scores = b.Linear(b.Unary("Relu", hidden), "gliner.scorer.out.weight", "gliner.scorer.out.bias");                 // [G, 32, C, 3]
        return OuterReshape(b, scores, groups * rows, TypeCapacity * 3);
    }

    // Linear(4D) → ReLU → Linear(D): GLiNER's create_projection_layer (dropout is inactive at inference).
    private static Value Mlp(GraphBuilder b, Value x, string name)
        => b.Linear(b.Unary("Relu", b.Linear(x, name + ".in.weight", name + ".in.bias")), name + ".out.weight", name + ".out.bias");

    // One direction of PyTorch's LSTM layer: gates = x W_ih^T + b_ih + b_hh in (i, f, g, o) order, the recurrence on the Lstm op (one per
    // span of `spans`).
    private static Value Lstm(GraphBuilder b, Value x, Value spans, string prefix, string suffix, bool reverse)
    {
        var gates = b.Linear(x, prefix + "weight_ih" + suffix, prefix + "bias_ih" + suffix);
        if (b.HasWeight(prefix + "bias_hh" + suffix))
        {
            gates = b.Add(gates, b.Weight(prefix + "bias_hh" + suffix));
        }

        return b.Emit1("Lstm", [gates, b.Weight(prefix + "weight_hh" + suffix), spans], Attributes.From(("reverse", reverse)));
    }
}
