using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// Emits Pocket TTS' flow language model as graphs of generic ops: the step graph (pre-norm transformer layers with layer norms, a fused query / key / value projection
/// (or three separate ones, as llama.cpp's GGUF stores them),
/// rotary attention over adjacent pairs, causal attention over key-value caches and a tanh-GELU MLP; the output norm and the end-of-speech head) and the flow network
/// (an MLP with adaptive layer norms conditioned on the transformer's output and the time embedding, Lagrangian self-distillation).
/// </summary>
internal static class PocketTtsGraph
{
    /// <summary>The step graph.</summary>
    public const string StepGraph = "pocket_step";

    /// <summary>The flow network graph.</summary>
    public const string FlowGraph = "pocket_flow";

    /// <summary>The step graph's input rows [T, hidden] (text embeddings or projected latents).</summary>
    public const string RowsInput = "rows";

    /// <summary>The step graph's rotary positions [T, 1].</summary>
    public const string PositionsInput = "positions";

    /// <summary>The step graph's output norm rows [T, hidden].</summary>
    public const string HiddenOutput = "hidden";

    /// <summary>The step graph's end-of-speech logits [T, 1].</summary>
    public const string EosOutput = "eos";

    /// <summary>The flow graph's conditioning rows [N, hidden] (the step graph's <see cref="HiddenOutput"/>).</summary>
    public const string ConditionInput = "condition";

    /// <summary>The flow graph's current latents [N, latent].</summary>
    public const string LatentInput = "latent";

    /// <summary>The flow graph's time conditioning [N, flow width] (the mean of the time embeddings, computed on the host).</summary>
    public const string TimeInput = "time";

    /// <summary>The flow graph's flow direction [N, latent].</summary>
    public const string VelocityOutput = "velocity";

    /// <summary>The prefix of the transformer's weights.</summary>
    public const string LayerPrefix = "flow_lm.transformer.layers.";

    /// <summary>The prefix of the flow network's weights.</summary>
    public const string FlowPrefix = "flow_lm.flow_net.";

    /// <summary>The voice's precomputed keys of layer <paramref name="layer"/> [S, heads, head width] (written at row 0).</summary>
    /// <param name="layer">The layer.</param>
    public static string VoiceKeysInput(int layer) => $"voice_k.{layer}";

    /// <summary>The voice's precomputed values of layer <paramref name="layer"/> [S, heads, head width].</summary>
    /// <param name="layer">The layer.</param>
    public static string VoiceValuesInput(int layer) => $"voice_v.{layer}";

    /// <summary>The key-value caches of the transformer (f32).</summary>
    /// <param name="p">The hyper-parameters.</param>
    public static StateDefinition[] States(PocketTtsParameters p)
    {
        var states = new List<StateDefinition>();
        for (int il = 0; il < p.Layers; il++)
        {
            string g = $"{LayerPrefix}{il}";
            var shape = new Shape(Dim.Sym(WellKnown.ContextSymbol), p.Heads, p.HeadDim);
            states.Add(new StateDefinition { Name = $"{g}.k_cache", Type = DataType.F32, Shape = shape, Kind = StateKind.KeyCache, Group = g });
            states.Add(new StateDefinition { Name = $"{g}.v_cache", Type = DataType.F32, Shape = shape, Kind = StateKind.ValueCache, Group = g });
        }

        return [.. states];
    }

    /// <summary>
    /// Builds the step graph: the voice's keys and values (<see cref="WellKnown.EncoderSymbol"/> rows, usually 0) are written into the caches from row 0, then the
    /// <see cref="WellKnown.TokenSymbol"/> input rows run through the transformer at the cache rows from <see cref="WellKnown.PastScalar"/> on.
    /// </summary>
    /// <param name="p">The hyper-parameters.</param>
    /// <param name="weights">Finds a weight by name.</param>
    /// <param name="states">The states of <see cref="States"/>.</param>
    public static ComputeGraph BuildStep(PocketTtsParameters p, Func<string, WeightInfo?> weights, StateDefinition[] states)
    {
        var b = new GraphBuilder(StepGraph, weights);
        var rows = Dim.Sym(WellKnown.TokenSymbol);
        var voiceRows = Dim.Sym(WellKnown.EncoderSymbol);
        var x = b.Input(RowsInput, InputRole.Other, DataType.F32, new Shape(rows, p.Hidden));
        var positions = b.Input(PositionsInput, InputRole.Positions, DataType.I32, new Shape(rows, 1));
        var rope = Attributes.From(("dims", (long)p.HeadDim), ("base", p.RopeBase), ("style", "normal"));
        for (int il = 0; il < p.Layers; il++)
        {
            using var _ = b.Group($"{LayerPrefix}{il}");
            string n = $"{LayerPrefix}{il}.";
            var kc = b.State(states[2 * il]);
            var vc = b.State(states[(2 * il) + 1]);
            b.CacheWrite(kc, b.Input(VoiceKeysInput(il), InputRole.Other, DataType.F32, new Shape(voiceRows, p.Heads, p.HeadDim)), WellKnown.SourcePastScalar);
            b.CacheWrite(vc, b.Input(VoiceValuesInput(il), InputRole.Other, DataType.F32, new Shape(voiceRows, p.Heads, p.HeadDim)), WellKnown.SourcePastScalar);

            var h = TowerBlocks.LayerNorm(b, x, n + "norm1", PocketTtsParameters.Eps);
            Value q, k, v;
            if (weights(n + "self_attn.in_proj.weight") is not null)
            {
                var qkv = b.Linear(h, n + "self_attn.in_proj.weight");
                (q, k, v) = (Heads(b, qkv, 0, p), Heads(b, qkv, 1, p), Heads(b, qkv, 2, p));
            }
            else
            {
                // llama.cpp's GGUF stores the fused projection as three matrices.
                (q, k, v) = (Heads(b, h, n + "self_attn.q_proj.weight", p), Heads(b, h, n + "self_attn.k_proj.weight", p), Heads(b, h, n + "self_attn.v_proj.weight", p));
            }

            q = b.Emit1("Rope", [q, positions], rope);
            k = b.Emit1("Rope", [k, positions], rope);
            b.CacheWrite(kc, k);
            b.CacheWrite(vc, v);
            var attention = b.CachedAttention(q, kc, vc, 1f / MathF.Sqrt(p.HeadDim));
            x = b.Add(x, b.Linear(b.Reshape(attention, 0, p.Hidden), n + "self_attn.out_proj.weight"));

            h = TowerBlocks.LayerNorm(b, x, n + "norm2", PocketTtsParameters.Eps);
            x = b.Add(x, b.Linear(b.Unary("GeluTanh", b.Linear(h, n + "linear1.weight")), n + "linear2.weight"));
        }

        x = TowerBlocks.LayerNorm(b, x, "flow_lm.out_norm", PocketTtsParameters.Eps);
        b.Output(HiddenOutput, x);
        b.Output(EosOutput, b.Linear(x, "flow_lm.out_eos.weight", "flow_lm.out_eos.bias"));
        return b.Build();
    }

    /// <summary>Builds the flow network: <c>(condition, latent, time) → velocity</c>.</summary>
    /// <param name="p">The hyper-parameters.</param>
    /// <param name="weights">Finds a weight by name.</param>
    public static ComputeGraph BuildFlow(PocketTtsParameters p, Func<string, WeightInfo?> weights)
    {
        var b = new GraphBuilder(FlowGraph, weights);
        var rows = Dim.Sym(WellKnown.TokenSymbol);
        int f = p.FlowDim;
        var condition = b.Input(ConditionInput, InputRole.Other, DataType.F32, new Shape(rows, p.Hidden));
        var latent = b.Input(LatentInput, InputRole.Other, DataType.F32, new Shape(rows, p.LatentDim));
        var time = b.Input(TimeInput, InputRole.Other, DataType.F32, new Shape(rows, f));
        string a = FlowPrefix;
        var y = b.Add(b.Linear(condition, a + "cond_embed.weight", a + "cond_embed.bias"), time);
        var x = b.Linear(latent, a + "input_proj.weight", a + "input_proj.bias");
        var activated = b.Silu(y);
        for (int i = 0; i < p.FlowDepth; i++)
        {
            using var _ = b.Group($"{a}res_blocks.{i}");
            string n = $"{a}res_blocks.{i}.";
            var modulation = b.Linear(activated, n + "adaLN_modulation.1.weight", n + "adaLN_modulation.1.bias");
            var h = TowerBlocks.LayerNorm(b, x, n + "in_ln", PocketTtsParameters.FlowEps);
            h = Modulate(b, h, b.Slice(modulation, 1, 0, f), b.Slice(modulation, 1, f, f));
            h = b.Linear(b.Silu(b.Linear(h, n + "mlp.0.weight", n + "mlp.0.bias")), n + "mlp.2.weight", n + "mlp.2.bias");
            x = b.Add(x, b.Mul(b.Slice(modulation, 1, 2 * f, f), h));
        }

        var final = b.Linear(activated, a + "final_layer.adaLN_modulation.1.weight", a + "final_layer.adaLN_modulation.1.bias");
        var ones = new float[f];
        ones.AsSpan().Fill(1f);
        var normed = b.Emit1("LayerNorm",
            [x, b.Constant("flow_norm_weight", DataType.F32, new Shape(f), System.Runtime.InteropServices.MemoryMarshal.AsBytes(ones.AsSpan()).ToArray()),
                b.Constant("flow_norm_bias", DataType.F32, new Shape(f), new byte[f * sizeof(float)])],
            Attributes.From(("eps", PocketTtsParameters.FlowEps)));
        x = Modulate(b, normed, b.Slice(final, 1, 0, f), b.Slice(final, 1, f, f));
        b.Output(VelocityOutput, b.Linear(x, a + "final_layer.linear.weight", a + "final_layer.linear.bias"));
        return b.Build();
    }

    // x · (1 + scale) + shift.
    private static Value Modulate(GraphBuilder b, Value x, Value shift, Value scale) => b.Add(b.Mul(x, b.Scale(scale, 1f, 1f)), shift);

    // A separate projection as [T, heads, head width].
    private static Value Heads(GraphBuilder b, Value h, string weight, PocketTtsParameters p) => b.Reshape(b.Linear(h, weight), 0, p.Heads, p.HeadDim);

    // Part `part` (0 = queries, 1 = keys, 2 = values) of the fused projection as [T, heads, head width].
    private static Value Heads(GraphBuilder b, Value qkv, int part, PocketTtsParameters p)
        => b.Reshape(b.Contiguous(b.Slice(qkv, 1, part * (long)p.Hidden, p.Hidden)), 0, p.Heads, p.HeadDim);
}
