using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// The graphs of MiniCPM-o 2.6's ChatTTS decoder (<see cref="MiniCpmoChatTtsAdapter"/>): the Llama step over a KV cache (<see cref="StepGraph"/>) and the
/// DVAE's decoding half (<see cref="DvaeGraph"/>); Vocos is <see cref="VocosGraph"/>.
/// </summary>
internal static class MiniCpmoChatTtsGraphs
{
    /// <summary>The Llama step graph.</summary>
    public const string StepGraph = "chattts.step";

    /// <summary>The DVAE decoder graph.</summary>
    public const string DvaeGraph = "chattts.dvae";

    /// <summary>The input rows [rows, width] (f32: text embedding rows, the projected speaker row, or the sum of the four code embeddings).</summary>
    public const string EmbeddingInput = "embedding";

    /// <summary>The rotary positions [rows, 1] (i32; the reference's position ids, not the cache slots).</summary>
    public const string PositionsInput = "positions";

    /// <summary>
    /// The cache slots each row attends [rows, keys] (i32; entries below 0 are skipped; keys is the position limit, the rest padded with -1): the streaming text mask of <c>make_streaming_chunk_mask_generation</c>
    /// (text slots become visible ten at a time as the audio advances, padding and the audio start slot never) as a key selection.
    /// </summary>
    public const string SelectionInput = "selection";


    /// <summary>The logits of the four code heads [rows, 4 · codes].</summary>
    public const string LogitsOutput = "logits";

    /// <summary>The DVAE decoder's input [frames, 512] (f32: the quantizer's features, two frames per code row).</summary>
    public const string FeaturesInput = "features";

    /// <summary>The mel spectrogram [frames, mel bins] (time-major).</summary>
    public const string MelOutput = "mel";

    /// <summary>The KV cache states (full multi-head attention, one key and one value cache per layer).</summary>
    /// <param name="layers">The layer count.</param>
    /// <param name="heads">The head count.</param>
    /// <param name="headDim">The head width.</param>
    /// <param name="options">The adapter options (the cache type).</param>
    public static StateDefinition[] States(int layers, int heads, int headDim, AdapterOptions options)
    {
        var states = new StateDefinition[2 * layers];
        for (int il = 0; il < layers; il++)
        {
            string g = $"chattts.layers.{il}";
            var shape = new Shape(Dim.Sym(WellKnown.ContextSymbol), heads, headDim);
            states[2 * il] = new StateDefinition { Name = $"{g}.k_cache", Type = options.KvCacheTypeFor(headDim), Shape = shape, Kind = StateKind.KeyCache, Group = g };
            states[(2 * il) + 1] = new StateDefinition { Name = $"{g}.v_cache", Type = options.KvCacheTypeFor(headDim), Shape = shape, Kind = StateKind.ValueCache, Group = g };
        }

        return states;
    }

    /// <summary>
    /// The Llama step (transformers' <c>LlamaModel</c> as <c>ConditionalChatTTS.model</c> configures it: pre-norm RMSNorm, rotate-half RoPE, SiLU-gated MLP, no
    /// biases), the rows' keys and values written at the cache's current end, each row attending the cache slots its selection lists, then the final norm and
    /// the four code heads stacked.
    /// </summary>
    /// <param name="weights">Finds a weight by name.</param>
    /// <param name="states">The states of <see cref="States"/>.</param>
    /// <param name="layers">The layer count.</param>
    /// <param name="hidden">The width.</param>
    /// <param name="heads">The head count.</param>
    /// <param name="eps">The RMSNorm epsilon.</param>
    /// <param name="ropeBase">The RoPE base.</param>
    /// <param name="keys">The selection's width (the most cache slots a row can attend: the position limit).</param>
    public static ComputeGraph Step(Func<string, WeightInfo?> weights, StateDefinition[] states, int layers, int hidden, int heads, float eps, float ropeBase, int keys)
    {
        var b = new GraphBuilder(StepGraph, weights);
        var rows = Dim.Sym(WellKnown.TokenSymbol);
        int headDim = hidden / heads;
        var x = b.Input(EmbeddingInput, InputRole.Other, DataType.F32, new Shape(rows, hidden));
        var positions = b.Input(PositionsInput, InputRole.Positions, DataType.I32, new Shape(rows, 1));
        var selection = b.Input(SelectionInput, InputRole.Other, DataType.I32, new Shape(rows, keys));
        var rope = Attributes.From(("dims", (long)headDim), ("base", ropeBase), ("style", "neox"));
        float scale = 1f / MathF.Sqrt(headDim);
        b.RuntimeScalar(WellKnown.PastScalar);
        for (int il = 0; il < layers; il++)
        {
            using var _ = b.Group($"chattts.layers.{il}");
            string n = $"chattts.layers.{il}.";
            var h = b.RmsNorm(x, b.Weight(n + "input_norm.weight"), eps);
            var kc = b.State(states[2 * il]);
            var vc = b.State(states[(2 * il) + 1]);
            b.CacheWrite(kc, b.Emit1("Rope", [b.Reshape(b.Linear(h, n + "attention.k.weight"), 0, heads, headDim), positions], rope));
            b.CacheWrite(vc, b.Reshape(b.Linear(h, n + "attention.v.weight"), 0, heads, headDim));
            var q = b.Emit1("Rope", [b.Reshape(b.Linear(h, n + "attention.q.weight"), 0, heads, headDim), positions], rope);
            var attention = b.Emit1("CachedAttention", [q, kc, vc, selection], Attributes.From(("scale", scale), ("offset", WellKnown.PastScalar), ("selection", true)));
            x = b.Add(x, b.Linear(b.Reshape(attention, 0, hidden), n + "attention.o.weight"));
            h = b.RmsNorm(x, b.Weight(n + "post_attention_norm.weight"), eps);
            x = b.Add(x, b.Linear(b.Mul(b.Silu(b.Linear(h, n + "mlp.gate.weight")), b.Linear(h, n + "mlp.up.weight")), n + "mlp.down.weight"));
        }

        x = b.RmsNorm(x, b.Weight("chattts.output_norm.weight"), eps);
        b.Output(LogitsOutput, b.Linear(x, "chattts.head.weight"));
        return b.Build();
    }

    /// <summary>
    /// ChatTTS' <c>DVAEDecoder</c> and <c>out_conv</c> over the quantizer's features (time-major): <c>conv_in</c> (convolution of width 3, GELU, convolution of
    /// width 3), ConvNeXt blocks (depthwise convolution of width 7 and dilation 2, LayerNorm, pointwise expansion with GELU, projection, layer scale
    /// <c>coef</c>, residual), the 1×1 <c>conv_out</c>, then <c>out_conv</c> (width 3) and the per-bin scale <c>coef</c>.
    /// </summary>
    /// <param name="weights">Finds a weight by name.</param>
    /// <param name="blocks">The ConvNeXt block count.</param>
    /// <param name="channels">The input width (the quantizer's group width).</param>
    public static ComputeGraph Dvae(Func<string, WeightInfo?> weights, int blocks, int channels)
    {
        var b = new GraphBuilder(DvaeGraph, weights);
        var x = b.Input(FeaturesInput, InputRole.Other, DataType.F32, new Shape(Dim.Sym(WellKnown.TokenSymbol), channels));
        string p = "chattts.dvae.decoder.";
        var pad1 = Attributes.From(("pad_left", 1L), ("pad_right", 1L));
        x = b.Emit1("Conv1d", [x, b.Weight(p + "conv_in.0.weight"), b.Weight(p + "conv_in.0.bias")], pad1);
        x = b.Emit1("Conv1d", [b.Unary("Gelu", x), b.Weight(p + "conv_in.2.weight"), b.Weight(p + "conv_in.2.bias")], pad1);
        long dim = x.Shape[1].Fixed;
        for (int i = 0; i < blocks; i++)
        {
            string m = $"{p}decoder_block.{i}.";
            using var _ = b.Group(m.TrimEnd('.'));
            var y = b.Emit1("Conv1d", [x, b.Weight(m + "dwconv.weight"), b.Weight(m + "dwconv.bias")],
                Attributes.From(("pad_left", 6L), ("pad_right", 6L), ("dilation", 2L), ("groups", dim)));
            y = b.Emit1("LayerNorm", [y, b.Weight(m + "norm.weight"), b.Weight(m + "norm.bias")], Attributes.From(("eps", 1e-6f)));
            y = b.Linear(b.Unary("Gelu", b.Linear(y, m + "pwconv1.weight", m + "pwconv1.bias")), m + "pwconv2.weight", m + "pwconv2.bias");
            x = b.Add(x, b.Mul(y, b.Weight(m + "coef")));
        }

        x = b.Emit1("Conv1d", [x, b.Weight(p + "conv_out.weight")]);
        x = b.Emit1("Conv1d", [x, b.Weight("chattts.dvae.out_conv.weight")], pad1);
        b.Output(MelOutput, b.Mul(x, b.Weight("chattts.dvae.coef")));
        return b.Build();
    }
}
