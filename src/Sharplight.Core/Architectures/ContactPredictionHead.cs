using Sharplight.Graph;
using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// The graph side of ESM's contact-prediction head (<see cref="WellKnown.PredictContactsGraph"/>): the trunk runs as in the other packed graphs,
/// and every attention layer also exports its queries (rotated and multiplied by the attention scale) and keys (rotated) as
/// <see cref="WellKnown.AttentionQueriesKeysOutput"/> [T, channels · 2·D]: per channel (layer-major, then head; the order of
/// <c>contact_head.regression.weight</c> [1, layers · heads]) the head's D query values followed by its D key values. The graph IR has one
/// symbolic (outermost) axis, so the [T, T] attention maps cannot be graph values; the client (<c>Sharplight.Bio.BioContactHead</c>) computes
/// the probabilities, the symmetrization, the average product correction and the logistic regression from these rows on the host.
/// </summary>
internal static class ContactPredictionHead
{
    /// <summary>The regression weight [1, layers · heads].</summary>
    public const string RegressionWeight = "contact_head.regression.weight";

    /// <summary>The regression bias [1].</summary>
    public const string RegressionBias = "contact_head.regression.bias";

    /// <summary>Whether <paramref name="src"/> is a biological sequence model with a masked-LM head and a contact-prediction head.</summary>
    /// <param name="src">The model source.</param>
    public static bool IsPresent(ModelSource src) => MaskedLmHead.IsPresent(src) && src.Weight(RegressionWeight) is not null;

    /// <summary>One layer's export: per head its scaled query and its key, [T, H · 2·D].</summary>
    /// <param name="b">The graph being built.</param>
    /// <param name="q">The rotated queries [T, H, D].</param>
    /// <param name="k">The rotated keys [T, H, D] (one key head per query head).</param>
    /// <param name="scale">The attention score scale.</param>
    /// <param name="heads">The layer's heads.</param>
    /// <param name="headDim">The head size.</param>
    public static Value Tap(GraphBuilder b, Value q, Value k, float scale, int heads, int headDim)
        => b.Reshape(b.Concat(2, b.Scale(q, scale), k), 0, heads * 2L * headDim);

    /// <summary>Emits <see cref="WellKnown.AttentionQueriesKeysOutput"/> from the layers' exports (in layer order).</summary>
    /// <param name="b">The graph being built.</param>
    /// <param name="taps">The exports of <see cref="Tap"/>.</param>
    /// <param name="channels">The heads the layers had; must equal the regression weight's channels.</param>
    public static void Output(GraphBuilder b, IReadOnlyList<Value> taps, int channels)
    {
        long expected = b.Weight(RegressionWeight).Shape[-1].Fixed;
        if (taps.Count == 0 || channels != expected)
        {
            throw new InvalidDataException($"{RegressionWeight} has {expected} channels; the layers have {channels} attention heads.");
        }

        b.Output(WellKnown.AttentionQueriesKeysOutput, taps.Count == 1 ? taps[0] : b.Concat(1, [.. taps]));
    }
}
