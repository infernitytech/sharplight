using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// MiniMax H3's audio VAE (diffusers' <c>AutoencoderKLMiniMaxH3Audio</c>) as two graphs over one mono channel; the two stereo channels are two runs
/// (the model codes them as two batch items, and the transformer's audio rows are channel-major: every latent of the left channel, then the right).
/// The latent length <see cref="WellKnown.TokenSymbol"/> is symbolic (40 latents per second at 32 kHz).
/// <list type="bullet">
/// <item><see cref="EncodeGraph"/>: the waveform <see cref="AudioInput"/> <c>[T · hop, 1]</c> (right-padded with zeros to a multiple of the hop by the caller)
/// and the attention spans <see cref="SpansInput"/> → the DAC encoder (snake residual units at dilations 1 / 3 / 9 and a strided convolution per rate), <c>pre_block</c> (a causal attention whose heads are
/// mean-pooled and whose head dimension is adaptively average-pooled to the latent width, beside a linear projection of the trunk, then a pre-norm GeGLU
/// MLP), the posterior mean <c>mean_proj</c> (the model always takes the mode), normalized with <c>latents_mean</c> / <c>latents_std</c>:
/// <see cref="LatentInput"/> <c>[T, latent channels]</c>.</item>
/// <item><see cref="DecodeGraph"/>: normalized latents <see cref="LatentInput"/> <c>[T, latent channels]</c> (the transformer's rows of one channel), denormalized,
/// <c>dec_in_proj</c> and BigVGAN (<see cref="BigVganBlocks"/>; replicated edges from the <see cref="EdgesInput"/> indices,
/// <see cref="BigVganBlocks.Edges"/> of the decoder rates) clamped to ±1: <see cref="AudioOutput"/> <c>[T · hop, 1]</c>.</item>
/// </list>
/// Canonical weights under <c>audio_vae.</c> (weight norms folded, snake parameters <c>[C]</c>): <c>encoder.conv_in</c>, <c>encoder.blocks.{i}.res{u}.snake1 /
/// conv1 / snake2 / conv2</c>, <c>encoder.blocks.{i}.snake / conv</c>, <c>encoder.snake_out</c>, <c>encoder.conv_out</c>, then the checkpoint's own names
/// <c>pre_block.*</c>, <c>mean_proj</c>, <c>dec_in_proj</c>, <c>decoder.*</c>, <c>latents_mean</c>, <c>latents_std</c>.
/// </summary>
internal static class MiniMaxH3AudioVaeGraphBuilder
{
    /// <summary>The weight prefix.</summary>
    public const string WeightPrefix = "audio_vae.";

    /// <summary>The decode graph's name.</summary>
    public const string DecodeGraph = "audio_vae_decode";

    /// <summary>The encode graph's name.</summary>
    public const string EncodeGraph = "audio_vae_encode";

    /// <summary>The normalized latents of one channel <c>[T, latent channels]</c>: the decode graph's input and the encode graph's output.</summary>
    public const string LatentInput = "audio_latent";

    /// <summary>The waveform of one channel <c>[T · hop, 1]</c>: the encode graph's input and the decode graph's output.</summary>
    public const string AudioInput = "audio";

    /// <summary>The decode graph's output (<see cref="AudioInput"/>).</summary>
    public const string AudioOutput = AudioInput;

    /// <summary>The decode graph's edge indices <c>[2 · stages]</c> (<see cref="BigVganBlocks.Edges"/>).</summary>
    public const string EdgesInput = "edges";

    /// <summary>The encode graph's attention spans <c>[T, 2]</c>: every row (0, T) (<see cref="Spans"/>; causal attention over the whole clip).</summary>
    public const string SpansInput = "spans";

    private const string P = WeightPrefix;
    private const string Constants = "audio_vae";
    private const float LayerNormEps = 1e-5f;
    private static readonly int[] s_unitDilations = [1, 3, 9];

    /// <summary>Builds the decode graph.</summary>
    /// <param name="weights">Looks up the weights.</param>
    /// <param name="p">The sizes.</param>
    public static ComputeGraph BuildDecoder(Func<string, WeightInfo?> weights, MiniMaxH3AudioVaeParameters p)
    {
        ArgumentNullException.ThrowIfNull(p);
        var b = new GraphBuilder(DecodeGraph, weights);
        var T = Dim.Sym(WellKnown.TokenSymbol);
        int stages = p.DecoderRates.Length;
        var latent = b.Input(LatentInput, InputRole.Other, DataType.F32, new Shape(T, p.LatentChannels));
        var edges = b.Input(EdgesInput, InputRole.Other, DataType.I32, new Shape(2 * stages));

        var x = b.Add(b.Mul(latent, b.Weight(P + "latents_std")), b.Weight(P + "latents_mean"));
        x = b.Conv1dModule(x, P + "dec_in_proj", 0);
        x = b.Conv1dModule(x, P + "decoder.conv_pre", 3);
        int channels = p.DecoderDim;
        int blocks = p.ResblockKernels.Length;
        int rounds = p.ResblockRounds;
        for (int s = 0; s < stages; s++)
        {
            using var _ = b.Group($"audio_vae.stage{s}");
            long rate = p.DecoderRates[s];
            long kernel = p.DecoderKernels[s];
            long crop = (kernel - rate) / 2;
            var up = $"{P}decoder.ups.{s}.0";
            x = b.Emit1("ConvTranspose1d", [x, b.Weight(up + ".weight"), b.Weight(up + ".bias")],
                Attributes.From(("stride", rate), ("crop_left", crop), ("crop_right", crop)));
            channels /= 2;
            var last = b.Slice(edges, 0, 2 * s, 1);
            var doubledLast = b.Slice(edges, 0, (2 * s) + 1, 1);
            Value? sum = null;
            for (int j = 0; j < blocks; j++)
            {
                var y = BigVganBlocks.AmpBlock(b, x, channels, p.ResblockKernels[j], p.ResblockDilations.AsSpan(rounds * j, rounds), last, doubledLast,
                    $"{P}decoder.resblocks.{(s * blocks) + j}.", Constants);
                sum = sum is null ? y : b.Add(sum, y);
            }

            x = b.Scale(sum!, 1f / blocks);
        }

        x = BigVganBlocks.AntiAliasedSnake(b, x, channels, P + "decoder.activation_post.act", b.Slice(edges, 0, 2 * (stages - 1), 1),
            b.Slice(edges, 0, (2 * stages) - 1, 1), Constants);
        x = b.Conv1dModule(x, P + "decoder.conv_post", 3, bias: false);
        b.Output(AudioOutput, b.Emit1("Clip", [x], Attributes.From(("min", -1f), ("max", 1f)), AudioOutput));
        return b.Build();
    }

    /// <summary>Builds the encode graph.</summary>
    /// <param name="weights">Looks up the weights.</param>
    /// <param name="p">The sizes.</param>
    public static ComputeGraph BuildEncoder(Func<string, WeightInfo?> weights, MiniMaxH3AudioVaeParameters p)
    {
        ArgumentNullException.ThrowIfNull(p);
        var b = new GraphBuilder(EncodeGraph, weights);
        var T = Dim.Sym(WellKnown.TokenSymbol);
        var audio = b.Input(AudioInput, InputRole.Other, DataType.F32, new Shape(T * p.Hop, 1));
        var spans = b.Input(SpansInput, InputRole.RowSpans, DataType.I32, new Shape(T, 2));

        // The DAC encoder.
        var x = b.Conv1dModule(audio, P + "encoder.conv_in", 3);
        for (int i = 0; i < p.EncoderRates.Length; i++)
        {
            using var _ = b.Group($"audio_vae.encoder{i}");
            string block = $"{P}encoder.blocks.{i}.";
            for (int u = 0; u < s_unitDilations.Length; u++)
            {
                x = VocoderBlocks.SnakeResidualUnit(b, x, $"{block}res{u}.", s_unitDilations[u], SnakeActivation.ApplyModule);
            }

            long stride = p.EncoderRates[i];
            x = SnakeActivation.ApplyModule(b, x, block + "snake");
            x = b.Conv1dModule(x, block + "conv", (stride + 1) / 2, stride: stride);
        }

        x = SnakeActivation.ApplyModule(b, x, P + "encoder.snake_out");
        x = b.Conv1dModule(x, P + "encoder.conv_out", 1);

        // pre_block: proj(norm3(x)) + attn(norm1(x)), then a residual GeGLU MLP.
        var h = b.Add(b.LinearModule(b.LayerNormModule(x, P + "pre_block.norm3", LayerNormEps), P + "pre_block.proj"),
            CausalAttention(b, p, b.LayerNormModule(x, P + "pre_block.norm1", LayerNormEps), spans));
        var m = b.LayerNormModule(b.LayerNormModule(h, P + "pre_block.norm2", LayerNormEps), P + "pre_block.mlp.norm", LayerNormEps);
        m = b.Mul(b.Unary("GeluTanh", b.LinearModule(m, P + "pre_block.mlp.w0")), b.LinearModule(m, P + "pre_block.mlp.w1"));
        h = b.Add(h, b.LinearModule(m, P + "pre_block.mlp.w2"));

        var mean = b.Conv1dModule(h, P + "mean_proj", 0);
        b.Output(LatentInput, b.Mul(b.Sub(mean, b.Weight(P + "latents_mean")), b.Unary("Recip", b.Weight(P + "latents_std")), LatentInput));
        return b.Build();
    }

    /// <summary>The <see cref="SpansInput"/> of a clip of <paramref name="frames"/> latents: (0, frames) per row.</summary>
    /// <param name="frames">The latents.</param>
    public static int[] Spans(int frames)
    {
        var spans = new int[2 * frames];
        for (int t = 0; t < frames; t++)
        {
            spans[(2 * t) + 1] = frames;
        }

        return spans;
    }

    // MiniMaxH3AudioCausalAttention: one bias-less qkv projection plus query / value biases (the key bias is zero), causal attention, the heads averaged
    // and the head dimension adaptively average-pooled to the latent width (both one constant matrix), then attn.proj.
    private static Value CausalAttention(GraphBuilder b, MiniMaxH3AudioVaeParameters p, Value x, Value spans)
    {
        int width = p.LatentDim;
        int heads = p.HeadCount;
        int headDim = width / heads;
        var qkv = b.Linear(x, P + "pre_block.attn.qkv.weight");
        var q = b.Reshape(b.Add(b.Slice(qkv, 1, 0, width), b.Weight(P + "pre_block.attn.q_bias")), 0, heads, headDim);
        var k = b.Reshape(b.Slice(qkv, 1, width, width), 0, heads, headDim);
        var v = b.Reshape(b.Add(b.Slice(qkv, 1, 2L * width, width), b.Weight(P + "pre_block.attn.v_bias")), 0, heads, headDim);
        var attention = b.Emit1("Attention", [q, k, v, spans], Attributes.From(("scale", 1f / MathF.Sqrt(headDim)), ("causal", true)));
        var pooled = b.MatMul(b.Reshape(attention, 0, width), b.Constant($"{Constants}.attn_pool", new Shape(p.LatentChannels, width), Pooling(heads, headDim, p.LatentChannels)));
        return b.LinearModule(pooled, P + "pre_block.attn.proj");
    }

    // [out, heads · headDim]: the mean over the heads of adaptive_avg_pool1d(headDim → out) (bin o averages [⌊o·D/out⌋, ⌈(o+1)·D/out⌉)).
    private static float[] Pooling(int heads, int headDim, int outputs)
    {
        var matrix = new float[outputs * heads * headDim];
        for (int o = 0; o < outputs; o++)
        {
            int start = o * headDim / outputs;
            int end = (((o + 1) * headDim) + outputs - 1) / outputs;
            float value = 1f / (heads * (end - start));
            for (int h = 0; h < heads; h++)
            {
                for (int d = start; d < end; d++)
                {
                    matrix[(o * heads * headDim) + (h * headDim) + d] = value;
                }
            }
        }

        return matrix;
    }
}
