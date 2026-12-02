using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>The hyper-parameters of Kyutai TTS's temporal transformer (the <c>decoder.*</c> keys of a <see cref="MoshiAdapter"/> model with cross-attention).</summary>
/// <param name="Layers">Layers.</param>
/// <param name="Hidden">Width.</param>
/// <param name="Heads">Attention heads (self- and cross-attention).</param>
/// <param name="Eps">The RMS norm epsilon.</param>
/// <param name="RopeBase">The rotary base (<c>max_period</c>).</param>
/// <param name="Context">The self-attention window in frames (the package's <c>context</c>: keys less than this many frames back).</param>
/// <param name="MaxFrames">The frames one generation holds at most (the KV cache length).</param>
/// <param name="TextDemux">Whether the text input carries a second text stream (two embedding rows through <c>out1</c> / <c>out2</c>).</param>
/// <param name="CrossAttention">Whether the layers cross-attend to a voice (<c>kyutai/tts-1.6b-en_fr</c>); <c>kyutai/tts-0.75b-en-public</c>'s do not (audio-prefix voices).</param>
internal sealed record MoshiTtsParameters(int Layers, int Hidden, int Heads, float Eps, float RopeBase, int Context, int MaxFrames, bool TextDemux, bool CrossAttention = true)
{
    /// <summary>The width of a head.</summary>
    public int HeadDim => Hidden / Heads;
}

/// <summary>
/// Emits the temporal step of Kyutai's delayed-streams TTS (<c>moshi.models.lm.LMModel.forward_text</c> with a fuser): the input row (<see cref="EmbeddingInput"/>, the host's sum of the
/// codebook embeddings and the summed conditions) plus the text embedding (with a second stream: the table rows of both tokens through <c>moshi.text_embedding.out1</c> /
/// <c>out2</c>), pre-norm layers of rotary self-attention over a KV cache limited to the last <see cref="MoshiTtsParameters.Context"/> frames, cross-attention (LayerNorm
/// <c>layers.{i}.cross_norm</c>) to the conditioning rows (the voice; projected into the <c>cross_k</c> / <c>cross_v</c> states once per generation, as Dia does) and the gated
/// SiLU MLP, then the output norm (without <see cref="MoshiTtsParameters.CrossAttention"/> the layers have no cross-attention, and the graph no condition and span inputs): the depformer's input (<see cref="HiddenOutput"/>) and the text logits (<see cref="LogitsOutput"/>).
/// </summary>
internal static class MoshiTtsGraph
{
    /// <summary>The graph name.</summary>
    public const string StepGraph = "moshi.tts_step";

    /// <summary>The input rows without the text embedding [rows, width] (f32).</summary>
    public const string EmbeddingInput = "embedding";

    /// <summary>The text embedding table's row of the first text stream's token [rows, width] (f32; zeros for none).</summary>
    public const string TextInput = "text";

    /// <summary>The text embedding table's row of the second text stream's token [rows, width] (f32; zeros for none).</summary>
    public const string SecondTextInput = "second_text";

    /// <summary>The frame positions [rows, 1] (i32).</summary>
    public const string PositionsInput = "positions";

    /// <summary>The cross-attention source [source rows, width] (f32); only the first step of a generation passes rows (they go into the states).</summary>
    public const string ConditionInput = "condition";

    /// <summary>The cross-attention key span of each row [rows, 2] (i32: 0 and the source rows).</summary>
    public const string SpansInput = "spans";

    /// <summary>The output after the final norm [rows, width] (the depformer's input).</summary>
    public const string HiddenOutput = "hidden";

    /// <summary>The text logits [rows, text head width] (<c>text_card_out</c>: the text vocabulary, or only the state machine's tokens).</summary>
    public const string LogitsOutput = "logits";

    /// <summary>The most cross-attention source rows (the package's 5 speaker slots of up to 128 voice frames).</summary>
    public const int MaxSourceRows = 640;

    /// <summary>The cache states: per layer the self-attention keys and values, and the cross-attention keys and values of the generation's source.</summary>
    public static StateDefinition[] States(MoshiTtsParameters p, AdapterOptions options)
    {
        var states = new List<StateDefinition>();
        for (int il = 0; il < p.Layers; il++)
        {
            string g = $"layers.{il}";
            var shape = new Shape(Dim.Sym(WellKnown.ContextSymbol), p.Heads, p.HeadDim);
            states.Add(new StateDefinition { Name = $"{g}.k_cache", Type = options.KvCacheTypeFor(p.HeadDim), Shape = shape, Kind = StateKind.KeyCache, Group = g });
            states.Add(new StateDefinition { Name = $"{g}.v_cache", Type = options.KvCacheTypeFor(p.HeadDim), Shape = shape, Kind = StateKind.ValueCache, Group = g });
            if (!p.CrossAttention)
            {
                continue;
            }

            var cross = new Shape(MaxSourceRows, p.Heads, p.HeadDim);
            states.Add(new StateDefinition { Name = $"{g}.cross_k", Type = DataType.F32, Shape = cross, Kind = StateKind.Other, Group = g });
            states.Add(new StateDefinition { Name = $"{g}.cross_v", Type = DataType.F32, Shape = cross, Kind = StateKind.Other, Group = g });
        }

        return [.. states];
    }

    /// <summary>Builds the step graph.</summary>
    /// <param name="p">The hyper-parameters.</param>
    /// <param name="weights">Finds a weight by name.</param>
    /// <param name="states">The states of <see cref="States"/>.</param>
    public static ComputeGraph Build(MoshiTtsParameters p, Func<string, WeightInfo?> weights, StateDefinition[] states)
    {
        var b = new GraphBuilder(StepGraph, weights);
        var rows = Dim.Sym(WellKnown.TokenSymbol);
        string t = MoshiAdapter.Architecture + ".text_embedding.";
        var x = b.Input(EmbeddingInput, InputRole.Other, DataType.F32, new Shape(rows, p.Hidden));
        if (p.TextDemux)
        {
            var first = b.Input(TextInput, InputRole.Other, DataType.F32, new Shape(rows, p.Hidden));
            var second = b.Input(SecondTextInput, InputRole.Other, DataType.F32, new Shape(rows, p.Hidden));
            x = b.Add(x, b.Add(b.Linear(first, t + "out1.weight"), b.Linear(second, t + "out2.weight")));
        }

        var positions = b.Input(PositionsInput, InputRole.Positions, DataType.I32, new Shape(rows, 1));
        var condition = p.CrossAttention ? b.Input(ConditionInput, InputRole.EncoderOutput, DataType.F32, new Shape(Dim.Sym(WellKnown.EncoderSymbol), p.Hidden)) : null;
        var spans = p.CrossAttention ? b.Input(SpansInput, InputRole.RowSpans, DataType.I32, new Shape(rows, 2)) : null;
        int stride = p.CrossAttention ? 4 : 2;
        float scale = 1f / MathF.Sqrt(p.HeadDim);
        var rope = Attributes.From(("dims", (long)p.HeadDim), ("base", p.RopeBase), ("style", "neox"));
        for (int il = 0; il < p.Layers; il++)
        {
            using var _ = b.Group($"layers.{il}");
            string n = $"layers.{il}.";
            var h = b.RmsNorm(x, b.Weight(n + "input_norm.weight"), p.Eps);
            var kc = b.State(states[stride * il]);
            var vc = b.State(states[(stride * il) + 1]);
            b.CacheWrite(kc, b.Emit1("Rope", [b.Reshape(b.Linear(h, n + "attention.k.weight"), 0, p.Heads, p.HeadDim), positions], rope));
            b.CacheWrite(vc, b.Reshape(b.Linear(h, n + "attention.v.weight"), 0, p.Heads, p.HeadDim));
            var q = b.Emit1("Rope", [b.Reshape(b.Linear(h, n + "attention.q.weight"), 0, p.Heads, p.HeadDim), positions], rope);
            var attention = b.Emit1("CachedAttention", [q, kc, vc], Attributes.From(("scale", scale), ("offset", WellKnown.PastScalar), ("window", p.Context)));
            x = b.Add(x, b.Linear(b.Reshape(attention, 0, p.Hidden), n + "attention.o.weight"));

            if (condition is not null)
            {
                h = TowerBlocks.LayerNorm(b, x, n + "cross_norm", 1e-5f);
                var ck = b.State(states[(4 * il) + 2]);
                var cv = b.State(states[(4 * il) + 3]);
                b.CacheWrite(ck, b.Reshape(b.Linear(condition, n + "cross_attention.k.weight"), 0, p.Heads, p.HeadDim), WellKnown.SourcePastScalar);
                b.CacheWrite(cv, b.Reshape(b.Linear(condition, n + "cross_attention.v.weight"), 0, p.Heads, p.HeadDim), WellKnown.SourcePastScalar);
                var cq = b.Reshape(b.Linear(h, n + "cross_attention.q.weight"), 0, p.Heads, p.HeadDim);
                var cross = b.Emit1("Attention", [cq, ck, cv, spans!], Attributes.From(("scale", scale), ("causal", false)));
                x = b.Add(x, b.Linear(b.Reshape(cross, 0, p.Hidden), n + "cross_attention.o.weight"));
            }

            h = b.RmsNorm(x, b.Weight(n + "post_attention_norm.weight"), p.Eps);
            x = b.Add(x, b.Linear(b.Mul(b.Silu(b.Linear(h, n + "mlp.gate.weight")), b.Linear(h, n + "mlp.up.weight")), n + "mlp.down.weight"));
        }

        x = b.RmsNorm(x, b.Weight("output_norm.weight"), p.Eps);
        b.Output(HiddenOutput, x);
        b.Output(LogitsOutput, b.Linear(x, "lm_head.weight"));
        return b.Build();
    }
}
