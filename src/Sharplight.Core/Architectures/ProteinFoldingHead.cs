using Sharplight.Graph;
using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// The graph side of ESMFold's folding head (<see cref="WellKnown.PredictStructureGraph"/>): the protein language model trunk runs as in the other
/// packed graphs, every hidden state (the input of each layer and the final normed output, transformers' <c>hidden_states</c>) is weighted by the
/// softmax of the learned <c>esm_s_combine</c> and summed, and <c>esm_s_mlp</c> (LayerNorm, Linear, ReLU, Linear) turns the sum into the folding
/// trunk's sequence state, output as <see cref="WellKnown.FoldingSequenceStateOutput"/> [T, C_s]. The folding trunk (pair representation
/// [L, L, C_z], triangle updates, recycling), the structure module and the confidence heads run on the host (<c>Sharplight.Bio.EsmFold</c>): the
/// graph IR has one symbolic (outermost) axis, so [L, L, C] values cannot be graph values. Their weights keep transformers' names under
/// <see cref="Prefix"/>.
/// </summary>
internal static class ProteinFoldingHead
{
    /// <summary>The name prefix of the folding head's weights (transformers' <c>EsmForProteinFolding</c> names outside <c>esm.*</c>).</summary>
    public const string Prefix = "esmfold.";

    /// <summary>The per-hidden-state mixing logits [layers + 1].</summary>
    public const string CombineWeight = Prefix + "esm_s_combine";

    /// <summary>LayerNorm epsilon of <c>esm_s_mlp.0</c> (PyTorch's default).</summary>
    private const float MlpNormEps = 1e-5f;

    /// <summary>Whether <paramref name="src"/> is a protein language model with ESMFold's folding head.</summary>
    /// <param name="src">The model source.</param>
    public static bool IsPresent(ModelSource src) => src.Weight(CombineWeight) is not null;

    /// <summary>Emits <see cref="WellKnown.FoldingSequenceStateOutput"/> from the trunk's hidden states.</summary>
    /// <param name="b">The graph being built.</param>
    /// <param name="src">The model source (the mixing logits are read at build time).</param>
    /// <param name="states">The hidden states in transformers' order: every layer's input, then the final normed output.</param>
    /// <exception cref="InvalidDataException">The mixing logits do not have one entry per hidden state.</exception>
    public static void Output(GraphBuilder b, ModelSource src, IReadOnlyList<Value> states)
    {
        var logits = WeightValues.ReadFloats(src.Weight(CombineWeight)!);
        if (logits.Length != states.Count)
        {
            throw new InvalidDataException($"{CombineWeight} has {logits.Length} entries; the trunk has {states.Count} hidden states.");
        }

        float max = logits.Max();
        double sum = logits.Sum(l => Math.Exp(l - max));
        Value? mixed = null;
        for (int i = 0; i < states.Count; i++)
        {
            var term = b.Scale(states[i], (float)(Math.Exp(logits[i] - max) / sum));
            mixed = mixed is null ? term : b.Add(mixed, term);
        }

        var s = b.LayerNormModule(mixed!, Prefix + "esm_s_mlp.0", MlpNormEps, "esm_s_norm");
        s = b.Unary("Relu", b.LinearModule(s, Prefix + "esm_s_mlp.1"));
        b.Output(WellKnown.FoldingSequenceStateOutput, b.LinearModule(s, Prefix + "esm_s_mlp.3", "esm_s_mlp"));
    }
}
