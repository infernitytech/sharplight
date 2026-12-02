using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// Emits one step of Moshi's depformer as a graph: the step's projection of the temporal transformer's output (<see cref="HiddenInput"/>) plus the embedding of the previous
/// token of the frame (<see cref="TokenInput"/>: the text token at step 0, the codebook <c>k - 1</c> code at step <c>k</c>), then the layers with the step's weights (no positional
/// embedding; shared RMS norms; attention over the frame's earlier steps, whose keys and values come in as <see cref="PastKeys"/> / <see cref="PastValues"/> and go out as
/// <see cref="Keys"/> / <see cref="Values"/>), and the step's codebook head (<see cref="LogitsOutput"/>). Kyutai TTS shares the input projection and the layer weights
/// between steps (<see cref="MoshiDepformerParameters.Schedule"/>: <c>depth.{set}.</c>), embeds codebooks low-rank (<c>depth.{k}.embedding.up.weight</c>) and muxes a second
/// text stream into step 0's token (<see cref="SecondTokenInput"/>, <c>depth.text_embedding.out1</c> / <c>out2</c>).
/// </summary>
internal static class MoshiDepformerGraph
{
    /// <summary>The temporal transformer's output row [1, temporal width] (f32).</summary>
    public const string HiddenInput = "hidden";

    /// <summary>The previous token of the frame [1] (i32).</summary>
    public const string TokenInput = "token";

    /// <summary>
    /// Step 0 of models with a second text stream (<see cref="MoshiDepformerParameters.TextDemux"/>): the second stream's token [1] (i32, clamped to 0 when absent);
    /// <see cref="TokenInput"/> is then the first stream's token.
    /// </summary>
    public const string SecondTokenInput = "second_token";

    /// <summary>Step 0 of models with a second text stream: 1 when the second stream has a token, 0 when not (f32 [1, 1]).</summary>
    public const string SecondScaleInput = "second_scale";

    /// <summary>The key span of the query: [0, step + 1] (i32 [1, 2]).</summary>
    public const string SpansInput = "spans";

    /// <summary>
    /// The first step's factor of the text token's embedding [1, 1] (f32: 1, or 0 for the zero token −1 that the package embeds as zeros, the text of an audio prefix; #1042).
    /// Packages written before it lack the input (their text tokens are never zero).
    /// </summary>
    public const string TokenScaleInput = "token_scale";

    /// <summary>The logits of the step's codebook [1, card].</summary>
    public const string LogitsOutput = "logits";

    /// <summary>The graph name of step <paramref name="step"/>.</summary>
    public static string GraphName(int step) => $"{MoshiAdapter.DepthPrefix}step{step}";

    /// <summary>The keys of layer <paramref name="layer"/> of the frame's earlier steps [step, heads, head width].</summary>
    public static string PastKeys(int layer) => $"past_key.{layer}";

    /// <summary>The values of layer <paramref name="layer"/> of the frame's earlier steps.</summary>
    public static string PastValues(int layer) => $"past_value.{layer}";

    /// <summary>The key of layer <paramref name="layer"/> of this step [1, heads, head width].</summary>
    public static string Keys(int layer) => $"key.{layer}";

    /// <summary>The value of layer <paramref name="layer"/> of this step.</summary>
    public static string Values(int layer) => $"value.{layer}";

    /// <summary>Builds the graph of step <paramref name="step"/>.</summary>
    /// <param name="p">The hyper-parameters.</param>
    /// <param name="step">The step (0 to <see cref="MoshiDepformerParameters.Steps"/> - 1).</param>
    /// <param name="weights">Finds a weight by its model name.</param>
    public static ComputeGraph Build(MoshiDepformerParameters p, int step, Func<string, WeightInfo?> weights)
    {
        string d = MoshiAdapter.DepthPrefix;
        string s = $"{d}{p.WeightSet(step)}.";
        var b = new GraphBuilder(GraphName(step), weights);
        var hidden = b.Input(HiddenInput, InputRole.Other, DataType.F32, new Shape(1, p.TemporalHidden));
        var token = b.Input(TokenInput, InputRole.TokenIds, DataType.I32, new Shape(1));
        var spans = b.Input(SpansInput, InputRole.RowSpans, DataType.I32, new Shape(1, 2));
        Value embedded;
        if (step == 0 && p.TextDemux)
        {
            var table = b.Weight(d + "text_embedding.weight");
            var second = b.Input(SecondTokenInput, InputRole.TokenIds, DataType.I32, new Shape(1));
            var scale = b.Input(SecondScaleInput, InputRole.Other, DataType.F32, new Shape(1, 1));
            var tokenScale = b.Input(TokenScaleInput, InputRole.Other, DataType.F32, new Shape(1, 1));
            embedded = b.Add(b.Mul(b.MatMul(b.Gather(table, token), b.Weight(d + "text_embedding.out1.weight")), tokenScale),
                b.Mul(b.MatMul(b.Gather(table, second), b.Weight(d + "text_embedding.out2.weight")), scale));
        }
        else
        {
            string table = step == 0 ? d + "text_embedding." : $"{d}{step}.embedding.";
            embedded = b.Gather(b.Weight(table + "weight"), token);
            if (p.LowRank && weights(table + "up.weight") is not null)
            {
                embedded = b.MatMul(embedded, b.Weight(table + "up.weight"));
            }

            if (step == 0)
            {
                embedded = b.Mul(embedded, b.Input(TokenScaleInput, InputRole.Other, DataType.F32, new Shape(1, 1)));
            }
        }

        var x = b.Add(b.MatMul(hidden, b.Weight(s + "input.weight")), embedded);
        var attention = Attributes.From(("scale", 1f / MathF.Sqrt(p.HeadDim)), ("causal", false));
        for (int il = 0; il < p.Layers; il++)
        {
            using var _ = b.Group($"{s}layers.{il}");
            string n = $"{s}layers.{il}.";
            var h = b.RmsNorm(x, b.Weight($"{d}layers.{il}.input_norm.weight"), p.Eps);
            var q = b.Reshape(b.MatMul(h, b.Weight(n + "attention.q.weight")), 1, p.Heads, p.HeadDim);
            var k = b.Reshape(b.MatMul(h, b.Weight(n + "attention.k.weight")), 1, p.Heads, p.HeadDim);
            var v = b.Reshape(b.MatMul(h, b.Weight(n + "attention.v.weight")), 1, p.Heads, p.HeadDim);
            b.Output(Keys(il), k);
            b.Output(Values(il), v);
            Value keys = k;
            Value values = v;
            if (step > 0)
            {
                var pastShape = new Shape(step, p.Heads, p.HeadDim);
                keys = b.Concat(0, b.Input(PastKeys(il), InputRole.Other, DataType.F32, pastShape), k);
                values = b.Concat(0, b.Input(PastValues(il), InputRole.Other, DataType.F32, pastShape), v);
            }

            var attended = b.Emit1("Attention", [q, keys, values, spans], attention);
            x = b.Add(x, b.MatMul(b.Reshape(attended, 1, p.Hidden), b.Weight(n + "attention.o.weight")));
            h = b.RmsNorm(x, b.Weight($"{d}layers.{il}.post_attention_norm.weight"), p.Eps);
            var gated = b.Mul(b.Silu(b.MatMul(h, b.Weight(n + "mlp.gate.weight"))), b.MatMul(h, b.Weight(n + "mlp.up.weight")));
            x = b.Add(x, b.MatMul(gated, b.Weight(n + "mlp.down.weight")));
        }

        b.Output(LogitsOutput, b.MatMul(x, b.Weight($"{d}{step}.head.weight")));
        return b.Build();
    }
}
