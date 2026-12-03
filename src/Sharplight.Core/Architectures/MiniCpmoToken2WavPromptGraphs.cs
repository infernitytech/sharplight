using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// The prompt pass of MiniCPM-o 4.5's token2wav (Step-Audio2's <c>CausalMaskedDiffWithXvec.setup_cache</c>), which turns a recording into a voice: the
/// flow over the prompt's speech tokens and mel with empty caches, keeping the keys, values and convolution rows every layer leaves behind. They are
/// the voice's prompt cache (<see cref="MiniCpmoToken2WavVoice"/>), in the layout the chunk graphs (<see cref="MiniCpmoToken2WavGraphs"/>) read.
/// <list type="bullet">
/// <item><see cref="EncodeGraph"/>: <c>UpsampleConformerEncoderV2.forward_chunk(last_chunk=False)</c> without caches over P prompt tokens followed by
/// three lookahead tokens (the reference repeats the first three prompt tokens): the pre-lookahead convolutions (zero rows in front of the second),
/// the conformer layers with relative-position attention over the prompt alone, the upsampling (four zero rows in front of its convolution), the
/// frame-rate layers and <c>encoder_proj</c>. Outputs <c>mu</c> [2P, 80], the speaker condition, every layer's keys | values (P rows at the token rate,
/// 2P at the frame rate) and the last two pre-lookahead / four upsampled rows.</item>
/// <item><see cref="EstimateGraph"/>: <c>DiT.forward_chunk</c> without caches over the prompt's 2P frames (cond = the prompt's mel for the conditional
/// evaluation): the velocity, every block's keys (after the q / k norm) | values, and the last two rows in front of each of its convolutions.</item>
/// </list>
/// Inputs and outputs keep the chunk graphs' names. The row selections are host inputs: <see cref="MiniCpmoToken2WavGraphs.RowsInput"/> 0 … P − 1 (the prompt
/// rows of the embedded tokens), <see cref="MiniCpmoToken2WavGraphs.LookaheadTailInput"/> P − 2, P − 1, <see cref="MiniCpmoToken2WavGraphs.UpsampleTailInput"/>
/// 2P − 4 … 2P − 1 and <see cref="MiniCpmoToken2WavGraphs.ConvTailInput"/> F − 2, F − 1.
/// </summary>
internal static class MiniCpmoToken2WavPromptGraphs
{
    /// <summary>The prompt encoder graph's name.</summary>
    public const string EncodeGraph = "t2w_encode_prompt";

    /// <summary>The prompt estimator graph's name.</summary>
    public const string EstimateGraph = "t2w_estimate_prompt";

    private const string Flow = "flow.";
    private const int Hidden = MiniCpmoToken2WavGraphs.Hidden;
    private const int Heads = MiniCpmoToken2WavGraphs.Heads;
    private const int HeadDim = MiniCpmoToken2WavGraphs.HeadDim;
    private const int MelBins = MiniCpmoToken2WavGraphs.MelBins;

    /// <summary>Builds the prompt encoder graph (prompt tokens: symbol <see cref="MiniCpmoToken2WavGraphs.PromptSymbol"/>).</summary>
    /// <param name="weights">Looks up the weights.</param>
    /// <param name="layers">Conformer layers at the token rate (6).</param>
    /// <param name="upLayers">Conformer layers at the frame rate (4).</param>
    /// <param name="lookahead">The pre-lookahead tokens (3).</param>
    public static ComputeGraph BuildEncoder(Func<string, WeightInfo?> weights, int layers, int upLayers, int lookahead)
    {
        var b = new GraphBuilder(EncodeGraph, weights);
        var P = Dim.Sym(MiniCpmoToken2WavGraphs.PromptSymbol);
        var one = Dim.Of(1);
        var up = P + P;
        var tokens = b.Input(MiniCpmoToken2WavGraphs.TokensInput, InputRole.TokenIds, DataType.I32, new Shape(P + Dim.Of(lookahead)));
        var distances = b.Input(MiniCpmoToken2WavGraphs.DistancesInput, InputRole.Positions, DataType.I32, new Shape(P + P - one, 1));
        var upDistances = b.Input(MiniCpmoToken2WavGraphs.UpDistancesInput, InputRole.Other, DataType.I32, new Shape(up + up - one, 1));
        var rows = b.Input(MiniCpmoToken2WavGraphs.RowsInput, InputRole.Other, DataType.I32, new Shape(P));
        var lookaheadRows = b.Input(MiniCpmoToken2WavGraphs.LookaheadTailInput, InputRole.Other, DataType.I32, new Shape(2));
        var upsampleRows = b.Input(MiniCpmoToken2WavGraphs.UpsampleTailInput, InputRole.Other, DataType.I32, new Shape(4));
        var speaker = b.Input(MiniCpmoToken2WavGraphs.SpeakerInput, InputRole.Other, DataType.F32, new Shape(1, 192));

        var x = b.Gather(b.Weight(Flow + "input_embedding.weight"), tokens, "t2w.token_embedding");
        x = MiniCpmoToken2WavGraphs.Embed(b, x, Flow + "encoder.embed.out");
        var positions = MiniCpmoToken2WavGraphs.PositionEmbeddings(b, distances, "t2w.positions");

        // PreLookaheadLayer.forward_chunk without a cache: the lookahead tokens are real, two zero rows stand in front of the second convolution.
        string pre = Flow + "encoder.pre_lookahead_layer.";
        var h = MiniCpmoToken2WavGraphs.Conv(b, x, pre + "conv1", 0, 0);
        h = b.Emit1("LeakyRelu", [h], Attributes.From(("alpha", 0.01f)));
        b.Output(MiniCpmoToken2WavGraphs.LookaheadCacheOutput, b.Gather(h, lookaheadRows));
        h = MiniCpmoToken2WavGraphs.Conv(b, h, pre + "conv2", 2, 0);
        x = b.Add(h, b.Gather(x, rows));
        for (int i = 0; i < layers; i++)
        {
            x = Layer(b, x, positions, MiniCpmoToken2WavGraphs.LayerCacheOutput(i), $"{Flow}encoder.encoders.{i}.");
        }

        // Upsample1D.forward_chunk without a cache: nearest ×2, four zero rows in front of the five-tap convolution.
        x = b.Emit1("Interpolate1d", [x], Attributes.From(("mode", "nearest"), ("up", 2L), ("down", 1L)));
        b.Output(MiniCpmoToken2WavGraphs.UpsampleCacheOutput, b.Gather(x, upsampleRows));
        x = MiniCpmoToken2WavGraphs.Conv(b, x, Flow + "encoder.up_layer.conv", 4, 0);
        x = MiniCpmoToken2WavGraphs.Embed(b, x, Flow + "encoder.up_embed.out");
        var upPositions = MiniCpmoToken2WavGraphs.PositionEmbeddings(b, upDistances, "t2w.up_positions");
        for (int i = 0; i < upLayers; i++)
        {
            x = Layer(b, x, upPositions, MiniCpmoToken2WavGraphs.LayerCacheOutput(layers + i), $"{Flow}encoder.up_encoders.{i}.");
        }

        x = MiniCpmoToken2WavGraphs.Norm(b, x, Flow + "encoder.after_norm", 1e-5f);
        b.Output(MiniCpmoToken2WavGraphs.MuOutput, b.Linear(x, Flow + "encoder_proj.weight", Flow + "encoder_proj.bias", MiniCpmoToken2WavGraphs.MuOutput));
        b.Output(MiniCpmoToken2WavGraphs.SpeakerOutput, MiniCpmoToken2WavGraphs.SpeakerCondition(b, speaker));
        return b.Build();
    }

    /// <summary>Builds the prompt estimator graph (frames: symbol <see cref="MiniCpmoToken2WavGraphs.FrameSymbol"/>).</summary>
    /// <param name="weights">Looks up the weights.</param>
    /// <param name="blocks">The DiT blocks (16).</param>
    public static ComputeGraph BuildEstimator(Func<string, WeightInfo?> weights, int blocks)
    {
        var b = new GraphBuilder(EstimateGraph, weights);
        var F = Dim.Sym(MiniCpmoToken2WavGraphs.FrameSymbol);
        var sample = b.Input(MiniCpmoToken2WavGraphs.SampleInput, InputRole.Other, DataType.F32, new Shape(F, MelBins));
        var mu = b.Input(MiniCpmoToken2WavGraphs.MeanInput, InputRole.Other, DataType.F32, new Shape(F, MelBins));
        var speaker = b.Input(MiniCpmoToken2WavGraphs.ConditionSpeakerInput, InputRole.Other, DataType.F32, new Shape(1, MelBins));
        var cond = b.Input(MiniCpmoToken2WavGraphs.CondInput, InputRole.Other, DataType.F32, new Shape(F, MelBins));
        var time = b.Input(MiniCpmoToken2WavGraphs.TimeInput, InputRole.Other, DataType.F32, new Shape(1, 1));
        var convRows = b.Input(MiniCpmoToken2WavGraphs.ConvTailInput, InputRole.Other, DataType.I32, new Shape(2));
        string e = Flow + "decoder.estimator.";
        var activated = MiniCpmoToken2WavGraphs.TimeCondition(b, time, e);
        var spread = b.Add(b.Scale(mu, 0f), speaker);
        var x = b.Linear(b.Concat(1, sample, mu, spread, cond), e + "in_proj.weight", e + "in_proj.bias");
        for (int i = 0; i < blocks; i++)
        {
            x = Block(b, x, activated, convRows, i, $"{e}blocks.{i}.");
        }

        b.Output(MiniCpmoToken2WavGraphs.VelocityOutput, MiniCpmoToken2WavGraphs.FinalLayer(b, x, activated, e));
        return b.Build();
    }

    // DiTBlock.forward_chunk without caches: the block's keys | values and the rows in front of its convolutions become outputs.
    private static Value Block(GraphBuilder b, Value x, Value activated, Value convRows, int index, string p)
    {
        using var _ = b.Group(p.TrimEnd('.'));
        var modulation = b.Linear(activated, p + "adaLN_modulation.1.weight", p + "adaLN_modulation.1.bias");
        Value Chunk(int i) => b.Slice(modulation, 1, (long)i * Hidden, Hidden);

        var h = MiniCpmoToken2WavGraphs.Modulate(b, b.Emit1("LayerNorm", [x], Attributes.From(("eps", 1e-6f))), Chunk(0), Chunk(1));
        var q = MiniCpmoToken2WavGraphs.HeadNorm(b, b.Reshape(b.Linear(h, p + "attn.to_q.weight", p + "attn.to_q.bias"), 0, Heads, HeadDim), p + "attn.q_norm");
        var k = MiniCpmoToken2WavGraphs.HeadNorm(b, b.Reshape(b.Linear(h, p + "attn.to_k.weight", p + "attn.to_k.bias"), 0, Heads, HeadDim), p + "attn.k_norm");
        var v = b.Reshape(b.Linear(h, p + "attn.to_v.weight", p + "attn.to_v.bias"), 0, Heads, HeadDim);
        b.Output(MiniCpmoToken2WavGraphs.BlockCacheOutput(index), b.Concat(2, k, v));
        var attention = b.Emit1("Attention", [q, k, v], Attributes.From(("scale", 1f / MathF.Sqrt(HeadDim)), ("causal", false)), p + "attn");
        attention = b.Linear(b.Reshape(attention, 0, Hidden), p + "attn.proj.weight", p + "attn.proj.bias");
        x = b.Add(x, b.Mul(Chunk(2), attention));

        h = MiniCpmoToken2WavGraphs.Modulate(b, b.Emit1("LayerNorm", [x], Attributes.From(("eps", 1e-6f))), Chunk(6), Chunk(7));
        var first = b.Gather(h, convRows);
        h = MiniCpmoToken2WavGraphs.Conv(b, h, p + "conv.block.1", 2, 0);
        h = b.Unary("Mish", MiniCpmoToken2WavGraphs.Norm(b, h, p + "conv.block.3", 1e-5f));
        b.Output(MiniCpmoToken2WavGraphs.BlockConvOutput(index), b.Concat(1, first, b.Gather(h, convRows)));
        h = MiniCpmoToken2WavGraphs.Conv(b, h, p + "conv.block.6", 2, 0);
        x = b.Add(x, b.Mul(Chunk(8), h));

        h = MiniCpmoToken2WavGraphs.Modulate(b, b.Emit1("LayerNorm", [x], Attributes.From(("eps", 1e-6f))), Chunk(3), Chunk(4));
        h = b.Linear(b.Unary("GeluTanh", b.Linear(h, p + "mlp.fc1.weight", p + "mlp.fc1.bias")), p + "mlp.fc2.weight", p + "mlp.fc2.bias");
        return b.Add(x, b.Mul(Chunk(5), h), p + "out");
    }

    // A conformer layer over the prompt alone (as many queries as keys); its keys | values become an output.
    private static Value Layer(GraphBuilder b, Value x, Value positions, string cacheOutput, string p)
    {
        using var _ = b.Group(p.TrimEnd('.'));
        var h = MiniCpmoToken2WavGraphs.Norm(b, x, p + "norm_mha", 1e-12f);
        var q = b.Reshape(b.Linear(h, p + "self_attn.linear_q.weight", p + "self_attn.linear_q.bias"), 0, Heads, HeadDim);
        var k = b.Reshape(b.Linear(h, p + "self_attn.linear_k.weight", p + "self_attn.linear_k.bias"), 0, Heads, HeadDim);
        var v = b.Reshape(b.Linear(h, p + "self_attn.linear_v.weight", p + "self_attn.linear_v.bias"), 0, Heads, HeadDim);
        b.Output(cacheOutput, b.Concat(2, k, v));
        var relative = b.Reshape(b.Linear(positions, p + "self_attn.linear_pos.weight"), 0, Heads, HeadDim);
        var content = b.Add(q, b.Weight(p + "self_attn.pos_bias_u"));
        var position = b.Add(q, b.Weight(p + "self_attn.pos_bias_v"));
        var attention = b.Emit1("RelativeAttention", [content, position, k, v, relative], Attributes.From(("scale", 1f / MathF.Sqrt(HeadDim))), p + "attn");
        x = b.Add(x, b.Linear(b.Reshape(attention, 0, Hidden), p + "self_attn.linear_out.weight", p + "self_attn.linear_out.bias"));
        h = MiniCpmoToken2WavGraphs.Norm(b, x, p + "norm_ff", 1e-12f);
        var ff = b.Linear(b.Silu(b.Linear(h, p + "feed_forward.w_1.weight", p + "feed_forward.w_1.bias")), p + "feed_forward.w_2.weight", p + "feed_forward.w_2.bias");
        return b.Add(x, ff, p + "out");
    }
}
