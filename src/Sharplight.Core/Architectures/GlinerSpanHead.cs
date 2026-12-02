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
/// <c>gliner.prompt</c>); the logits are the dot products of every span with every type ([N, <see cref="TypeCapacity"/>]).
/// </summary>
internal static class GlinerSpanHead
{
    /// <summary>Entity types per pass (the fixed length of the type row input; a request with fewer types pads it).</summary>
    public const int TypeCapacity = 64;

    /// <summary>Whether the model has a GLiNER head.</summary>
    public static bool IsPresent(ModelSource src) => src.Has(CanonicalKeys.GlinerSpanMode);

    /// <summary>Declares the row tables and emits <see cref="WellKnown.LogitsOutput"/> [N, C] from the final hidden states <paramref name="hidden"/> [T, H].</summary>
    /// <exception cref="NotSupportedException">The span mode is not "markerV0".</exception>
    public static void Output(GraphBuilder b, ModelSource src, Value hidden)
    {
        string mode = src.Get<string>(CanonicalKeys.GlinerSpanMode);
        if (mode != "markerV0")
        {
            throw new NotSupportedException($"GLiNER span mode '{mode}' is not supported (markerV0).");
        }

        using var _ = b.Group("gliner");
        var words = b.Input(WellKnown.EntityWordRowsInput, InputRole.Other, DataType.I32, new Shape(Dim.Sym(WellKnown.EntityWordSymbol)));
        var types = b.Input(WellKnown.EntityTypeRowsInput, InputRole.Other, DataType.I32, new Shape(TypeCapacity));
        var spans = b.Input(WellKnown.EntitySpansInput, InputRole.Other, DataType.I32, new Shape(Dim.Sym(WellKnown.EntitySpanSymbol), 2));
        var h = b.HasWeight("gliner.projection.weight") ? b.Linear(hidden, "gliner.projection.weight", "gliner.projection.bias", "gliner_proj") : hidden;
        var w = b.Gather(h, words, "word_rows");                                                                               // [W, D]
        var t = b.Gather(h, types, "type_rows");                                                                               // [C, D]
        if (b.HasWeight("gliner.rnn.weight_ih"))
        {
            w = b.Concat(1, Lstm(b, w, "gliner.rnn.", "", reverse: false), Lstm(b, w, "gliner.rnn.", "_reverse", reverse: true));
        }

        var first = b.Reshape(b.Contiguous(b.Slice(spans, 1, 0, 1)), 0);
        var last = b.Reshape(b.Contiguous(b.Slice(spans, 1, 1, 1)), 0);
        var start = b.Gather(Mlp(b, w, "gliner.span.start"), first, "span_start");                                            // [N, D]
        var end = b.Gather(Mlp(b, w, "gliner.span.end"), last, "span_end");                                                   // [N, D]
        var span = Mlp(b, b.Unary("Relu", b.Concat(1, start, end)), "gliner.span.out");                                       // [N, D]
        var prompt = Mlp(b, t, "gliner.prompt");                                                                               // [C, D]
        b.Output(WellKnown.LogitsOutput, b.Emit1("BatchMatMul", [span, prompt], Attributes.From(("trans_b", true)), "entity_logits"));
    }

    // Linear(4D) → ReLU → Linear(D): GLiNER's create_projection_layer (dropout is inactive at inference).
    private static Value Mlp(GraphBuilder b, Value x, string name)
        => b.Linear(b.Unary("Relu", b.Linear(x, name + ".in.weight", name + ".in.bias")), name + ".out.weight", name + ".out.bias");

    // One direction of PyTorch's LSTM layer: gates = x W_ih^T + b_ih + b_hh in (i, f, g, o) order, the recurrence on the Lstm op.
    private static Value Lstm(GraphBuilder b, Value x, string prefix, string suffix, bool reverse)
    {
        var gates = b.Linear(x, prefix + "weight_ih" + suffix, prefix + "bias_ih" + suffix);
        if (b.HasWeight(prefix + "bias_hh" + suffix))
        {
            gates = b.Add(gates, b.Weight(prefix + "bias_hh" + suffix));
        }

        return b.Emit1("Lstm", [gates, b.Weight(prefix + "weight_hh" + suffix)], Attributes.From(("reverse", reverse)));
    }
}
