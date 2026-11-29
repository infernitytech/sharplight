using Sharplight.Graph;
using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// The token classification head of a bidirectional encoder built on the decoder layers (ModernBERT <c>*ForTokenClassification</c>): on every
/// normed hidden row, when the model has them, a dense layer <c>token_classifier.pre.{weight,bias}</c> [H, H] with the activation
/// <see cref="CanonicalKeys.ClassifierHeadActivation"/> (default gelu) and a norm <c>token_classifier.pre_norm</c> of the decoder's norm kind, then
/// <c>token_classifier.{weight,bias}</c> [labels, H], emitted as <see cref="WellKnown.LogitsOutput"/> [tokens, labels].
/// </summary>
internal static class TokenClassifierHead
{
    /// <summary>The weight whose presence makes a model a token classifier.</summary>
    public const string OutWeight = "token_classifier.weight";

    private const string OutBias = "token_classifier.bias";
    private const string PreWeight = "token_classifier.pre.weight";
    private const string PreBias = "token_classifier.pre.bias";
    private const string PreNormWeight = "token_classifier.pre_norm.weight";

    /// <summary>Whether the model has a token classification head.</summary>
    /// <param name="src">The model source.</param>
    public static bool IsPresent(ModelSource src) => src.Weight(OutWeight) is not null;

    /// <summary>The number of labels the head scores.</summary>
    /// <param name="src">The model source, which has the head.</param>
    public static int LabelCount(ModelSource src) => (int)src.Weight(OutWeight)!.Shape[0].Fixed;

    /// <summary>Emits the head's logits for every row of <paramref name="hidden"/>.</summary>
    /// <param name="b">The graph builder.</param>
    /// <param name="src">The model source (activation key).</param>
    /// <param name="hidden">The normed hidden rows [T, H].</param>
    /// <param name="norm">Applies the decoder's norm with the named weight.</param>
    public static void Output(GraphBuilder b, ModelSource src, Value hidden, Func<Value, string, Value> norm)
    {
        var x = hidden;
        if (b.HasWeight(PreWeight))
        {
            x = TowerBlocks.Activation(b, b.Linear(x, PreWeight, PreBias), src.Get(CanonicalKeys.ClassifierHeadActivation, "gelu"));
            if (b.HasWeight(PreNormWeight))
            {
                x = norm(x, PreNormWeight);
            }
        }

        b.Output(WellKnown.LogitsOutput, b.Linear(x, OutWeight, OutBias, "logits"));
    }
}
