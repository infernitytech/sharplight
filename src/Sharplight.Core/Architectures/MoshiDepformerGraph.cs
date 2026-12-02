using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>The hyper-parameters of Moshi's depformer (<c>moshi.depformer.*</c>).</summary>
/// <param name="Steps">The codebooks it predicts per frame, one weight set per step.</param>
/// <param name="Hidden">Its width.</param>
/// <param name="Layers">Its layers.</param>
/// <param name="Heads">Attention heads.</param>
/// <param name="Eps">The RMS norm epsilon.</param>
/// <param name="TemporalHidden">The width of the temporal transformer's output (the input of every step).</param>
/// <param name="Card">The codebook size (the logits of a step).</param>
internal sealed record MoshiDepformerParameters(int Steps, int Hidden, int Layers, int Heads, float Eps, int TemporalHidden, int Card)
{
    /// <summary>The width of a head.</summary>
    public int HeadDim => Hidden / Heads;
}

/// <summary>
/// Emits one step of Moshi's depformer as a graph: the step's projection of the temporal transformer's output (<see cref="HiddenInput"/>) plus the embedding of the previous
/// token of the frame (<see cref="TokenInput"/>: the text token at step 0, the codebook <c>k - 1</c> code at step <c>k</c>), then the layers with the step's weights (no positional
/// embedding; shared RMS norms; attention over the frame's earlier steps, whose keys and values come in as <see cref="PastKeys"/> / <see cref="PastValues"/> and go out as
/// <see cref="Keys"/> / <see cref="Values"/>), and the step's codebook head (<see cref="LogitsOutput"/>).
/// </summary>
internal static class MoshiDepformerGraph
{
    /// <summary>The temporal transformer's output row [1, temporal width] (f32).</summary>
    public const string HiddenInput = "hidden";

    /// <summary>The previous token of the frame [1] (i32).</summary>
    public const string TokenInput = "token";

    /// <summary>The key span of the query: [0, step + 1] (i32 [1, 2]).</summary>
    public const string SpansInput = "spans";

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
        string s = $"{d}{step}.";
        var b = new GraphBuilder(GraphName(step), weights);
        var hidden = b.Input(HiddenInput, InputRole.Other, DataType.F32, new Shape(1, p.TemporalHidden));
        var token = b.Input(TokenInput, InputRole.TokenIds, DataType.I32, new Shape(1));
        var spans = b.Input(SpansInput, InputRole.RowSpans, DataType.I32, new Shape(1, 2));
        var embedding = b.Weight(step == 0 ? d + "text_embedding.weight" : s + "embedding.weight");
        var x = b.Add(b.MatMul(hidden, b.Weight(s + "input.weight")), b.Gather(embedding, token));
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

        b.Output(LogitsOutput, b.MatMul(x, b.Weight(s + "head.weight")));
        return b.Build();
    }
}
