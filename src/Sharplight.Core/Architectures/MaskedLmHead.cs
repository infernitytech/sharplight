using Sharplight.Graph;
using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// The output of <see cref="WellKnown.PredictMaskedGraph"/> for bidirectional encoders of biological sequences (<see cref="CanonicalKeys.BioSequenceAlphabet"/>
/// set; ESM-2): the masked-LM head on every row — <c>mlm_head.dense.{weight,bias}</c>, GELU (erf), the norm <c>mlm_head.norm</c>, the vocabulary
/// projection <c>mlm_head.decoder.weight</c> [V, H] (else the tied <c>token_embedding.weight</c>) plus <c>mlm_head.decoder.bias</c> — concatenated with
/// the final hidden rows into <see cref="WellKnown.TokenFeaturesOutput"/> [T, V + H].
/// </summary>
internal static class MaskedLmHead
{
    /// <summary>Whether <paramref name="src"/> is a biological sequence model with a masked-LM head.</summary>
    /// <param name="src">The model source.</param>
    public static bool IsPresent(ModelSource src)
        => src.Get<string?>(CanonicalKeys.BioSequenceAlphabet, null) is not null && src.Weight("mlm_head.dense.weight") is not null;

    /// <summary>Emits <see cref="WellKnown.TokenFeaturesOutput"/> from the final hidden rows.</summary>
    /// <param name="b">The graph being built.</param>
    /// <param name="hidden">The final hidden rows [T, H] (after the trunk's output norm).</param>
    /// <param name="norm">Applies the norm with the given weight prefix (<c>mlm_head.norm</c>).</param>
    public static void Output(GraphBuilder b, Value hidden, Func<Value, string, Value> norm)
    {
        var h = norm(b.Unary("Gelu", b.Linear(hidden, "mlm_head.dense.weight", "mlm_head.dense.bias")), "mlm_head.norm");
        string decoder = b.HasWeight("mlm_head.decoder.weight") ? "mlm_head.decoder.weight" : "token_embedding.weight";
        var logits = b.Linear(h, decoder, "mlm_head.decoder.bias", "mlm_logits");
        b.Output(WellKnown.TokenFeaturesOutput, b.Concat(1, logits, hidden));
    }
}
