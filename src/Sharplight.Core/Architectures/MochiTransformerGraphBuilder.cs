using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.VideoGeneration;

namespace Sharplight.Architectures;

/// <summary>
/// Builds the denoiser graph (<see cref="VideoDiffusionGraphs.Denoise"/>) of a Mochi asymmetric diffusion transformer
/// (<c>MochiTransformer3DModel</c>) for one latent size and one prompt length: 2×2 patches of every latent frame are the video tokens,
/// the T5 states projected to the narrower caption width the text tokens; the conditioning is the timestep embedding plus an attention
/// pooling of the prompt's T5 states. Each block modulates both streams (RMS norms scaled by 1 + s, residuals RMS-normed and gated by
/// tanh), runs one joint attention over the video tokens (per-head RMS-normed q / k, RoPE with learned per-head frequencies over
/// (frame, row, column)) and the prompt's text tokens (padded keys masked), and a SwiGLU feed-forward per stream; the last block
/// updates only the video stream. The graph takes σ · 1000 and returns the flow velocity of <see cref="VideoDiffusionGraphs"/>:
/// Mochi's scheduler runs inverted (timestep (1 − σ) · 1000, prediction x₀ − ε), so the graph converts both.
/// </summary>
/// <remarks>
/// Canonical weights (diffusers names under <c>transformer.</c>): <c>patch_embed.proj.weight</c> [D, C·p·p] (the conv kernel flattened)
/// and bias, <c>time_embed.timestep_embedder.linear_1|linear_2</c>, <c>time_embed.pooler.to_kv|to_q|to_out</c>,
/// <c>time_embed.caption_proj</c>, <c>pos_frequencies</c> [3, H, d/2]; per block <c>transformer_blocks.{i}.</c> <c>norm1.linear</c>,
/// <c>norm1_context.linear</c> (<c>norm1_context.linear_1</c> in the last block), <c>attn1.to_q|to_k|to_v|to_out.0|add_q_proj|add_k_proj|add_v_proj|to_add_out</c>,
/// <c>attn1.norm_q|norm_k|norm_added_q|norm_added_k.weight</c> [d], <c>ff.net.0.proj</c> / <c>ff.net.2</c>, <c>ff_context.net.0.proj</c> /
/// <c>ff_context.net.2</c>; <c>norm_out.linear</c> (scale, then shift) and <c>proj_out</c>.
/// </remarks>
internal sealed class MochiTransformerGraphBuilder
{
    private const string P = "transformer.";
    private const float BlockEps = 1e-6f;
    private const float AttentionNormEps = 1e-5f;
    private const int FrequencyChannels = 256;

    /// <summary>The RoPE grid area the positions are scaled to (<c>MochiRoPE</c>'s base height × base width).</summary>
    private const double RopeTargetArea = 192.0 * 192.0;

    private readonly GraphBuilder _b;
    private readonly MochiHyperParameters _hp;
    private readonly long _frames;
    private readonly long _rows;
    private readonly long _columns;
    private readonly int _textRows;
    private readonly int _videoRows;
    private Value _cos = null!;
    private Value _sin = null!;
    private Value _keyBias = null!;
    private Value _modulationInput = null!;

    private MochiTransformerGraphBuilder(Func<string, WeightInfo?> weights, MochiHyperParameters hp, long latentFrames, long latentHeight, long latentWidth, int textRows)
    {
        _b = new GraphBuilder(VideoDiffusionGraphs.Denoise, weights);
        _hp = hp;
        _frames = latentFrames;
        _rows = latentHeight / hp.PatchSize;
        _columns = latentWidth / hp.PatchSize;
        _textRows = textRows;
        _videoRows = (int)(_frames * _rows * _columns);
    }

    /// <summary>Builds the graph.</summary>
    /// <param name="weights">Canonical weight lookup.</param>
    /// <param name="hp">The transformer hyper-parameters.</param>
    /// <param name="latentFrames">Latent frames.</param>
    /// <param name="latentHeight">Latent height (a multiple of the patch size).</param>
    /// <param name="latentWidth">Latent width (a multiple of the patch size).</param>
    /// <param name="textRows">Tokens of the text conditioning.</param>
    public static ComputeGraph Build(Func<string, WeightInfo?> weights, MochiHyperParameters hp, long latentFrames, long latentHeight, long latentWidth, int textRows)
        => new MochiTransformerGraphBuilder(weights, hp, latentFrames, latentHeight, latentWidth, textRows).Build();

    private ComputeGraph Build()
    {
        int p = _hp.PatchSize;
        var latent = _b.Input(VideoDiffusionGraphs.Latent, InputRole.Other, DataType.F32, new Shape(_hp.LatentChannels, _frames, _rows * p, _columns * p));
        var timestep = _b.Input(VideoDiffusionGraphs.Timestep, InputRole.Other, DataType.F32, new Shape(1));
        var context = _b.Input(VideoDiffusionGraphs.Context, InputRole.Other, DataType.F32, new Shape(_textRows, _hp.TextDim));
        var mask = _b.Input(VideoDiffusionGraphs.ContextMask, InputRole.Other, DataType.F32, new Shape(_textRows));
        DeclareRope();
        // (mask − 1) · 10⁹: padded text keys are ignored (diffusers drops them), the video keys never.
        var textKeyBias = _b.Scale(mask, 1e9f, -1e9f);
        var zeros = _b.Constant("video_key_bias", DataType.F32, new Shape(_videoRows), new byte[_videoRows * sizeof(float)]);
        _keyBias = _b.Concat(0, zeros, textKeyBias);

        Value text;
        using (_b.Group("conditioning"))
        {
            // Mochi's model timestep is (1 − σ) · 1000.
            var time = Linear(_b.Silu(Linear(Sinusoids(_b.Scale(timestep, -1f, 1000f)), P + "time_embed.timestep_embedder.linear_1")),
                P + "time_embed.timestep_embedder.linear_2");
            var conditioning = _b.Add(time, Pool(context, mask, textKeyBias));
            _modulationInput = _b.Silu(conditioning);
            text = Linear(context, P + "time_embed.caption_proj");
        }

        Value video;
        using (_b.Group("input"))
        {
            video = Linear(Patchify(latent), P + "patch_embed.proj");
        }

        for (int i = 0; i < _hp.LayerCount; i++)
        {
            using var _ = _b.Group($"blocks.{i}");
            (video, text) = Block(video, text, $"{P}transformer_blocks.{i}.", last: i == _hp.LayerCount - 1);
        }

        using (_b.Group("output"))
        {
            int d = _hp.HiddenSize;
            var modulation = Linear(_modulationInput, P + "norm_out.linear");
            var normed = _b.Emit1("LayerNorm", [video], Attributes.From(("eps", 1e-6f)));
            var modulated = _b.Add(_b.Mul(normed, _b.Scale(Chunk(modulation, 0, d), 1f, 1f)), Chunk(modulation, 1, d));
            // The flow velocity ε − x₀ is the negated Mochi prediction.
            _b.Output(VideoDiffusionGraphs.Prediction, Unpatchify(_b.Scale(Linear(modulated, P + "proj_out"), -1f)));
        }

        return _b.Build();
    }

    /// <summary>
    /// <c>MochiAttentionPool</c>: the masked mean of the T5 states is the single query of an attention over itself and the prompt's
    /// states (padding masked), projected to the model width.
    /// </summary>
    private Value Pool(Value context, Value mask, Value textKeyBias)
    {
        string p = P + "time_embed.pooler.";
        int e = _hp.TextDim;
        int heads = _hp.PoolHeads;
        var maskColumn = _b.Reshape(mask, _textRows, 1);
        var sum = _b.Emit1("Reduce", [_b.Mul(context, maskColumn)], Attributes.From(("mode", "sum"), ("axes", new[] { 0L }), ("keepdims", true)));
        var count = _b.Emit1("Reduce", [maskColumn], Attributes.From(("mode", "sum"), ("axes", new[] { 0L }), ("keepdims", true)));
        var clamped = _b.Emit1("Clip", [count], Attributes.From(("min", 1f), ("max", float.MaxValue)));
        var mean = _b.Mul(sum, _b.Unary("Recip", clamped));
        var tokens = _b.Concat(0, mean, context);
        var kv = Linear(tokens, p + "to_kv");
        var k = _b.Reshape(_b.Contiguous(_b.Slice(kv, 1, 0, e)), _textRows + 1, heads, e / heads);
        var v = _b.Reshape(_b.Contiguous(_b.Slice(kv, 1, e, e)), _textRows + 1, heads, e / heads);
        var q = _b.Reshape(Linear(mean, p + "to_q"), 1, heads, e / heads);
        var bias = _b.Concat(0, _b.Constant("pool_key_bias", DataType.F32, new Shape(1), new byte[sizeof(float)]), textKeyBias);
        var attended = _b.Emit1("Attention", [q, k, v, bias], Attributes.From(("scale", 1f / MathF.Sqrt(e / heads)), ("causal", false)));
        return Linear(_b.Reshape(attended, 1, e), p + "to_out");
    }

    private (Value Video, Value Text) Block(Value video, Value text, string p, bool last)
    {
        int d = _hp.HiddenSize;
        int c = _hp.TextWidth;
        var videoMod = Linear(_modulationInput, p + "norm1.linear");
        var normedVideo = _b.Mul(_b.RmsNorm(video, null, BlockEps), _b.Scale(Chunk(videoMod, 0, d), 1f, 1f));
        Value normedText;
        Value? textMod = null;
        if (last)
        {
            normedText = _b.Mul(_b.RmsNorm(text, null, BlockEps), _b.Scale(Linear(_modulationInput, p + "norm1_context.linear_1"), 1f, 1f));
        }
        else
        {
            textMod = Linear(_modulationInput, p + "norm1_context.linear");
            normedText = _b.Mul(_b.RmsNorm(text, null, BlockEps), _b.Scale(Chunk(textMod, 0, c), 1f, 1f));
        }

        var (videoAttention, textAttention) = Attend(normedVideo, normedText, p + "attn1", last);
        video = _b.Add(video, Gated(Linear(videoAttention, p + "attn1.to_out.0"), Chunk(videoMod, 1, d)));
        var hidden = _b.Mul(_b.RmsNorm(video, null, BlockEps), _b.Scale(Chunk(videoMod, 2, d), 1f, 1f));
        video = _b.Add(video, Gated(FeedForward(hidden, p + "ff"), Chunk(videoMod, 3, d)));
        if (last)
        {
            return (video, text);
        }

        text = _b.Add(text, Gated(Linear(textAttention!, p + "attn1.to_add_out"), Chunk(textMod!, 1, c)));
        var textHidden = _b.Mul(_b.RmsNorm(text, null, BlockEps), _b.Scale(Chunk(textMod!, 2, c), 1f, 1f));
        text = _b.Add(text, Gated(FeedForward(textHidden, p + "ff_context"), Chunk(textMod!, 3, c)));
        return (video, text);
    }

    /// <summary><c>MochiModulatedRMSNorm</c> with tanh(gate) as the scale: the residual branch RMS-normed and gated.</summary>
    private Value Gated(Value x, Value gate) => _b.Mul(_b.RmsNorm(x, null, BlockEps), _b.Unary("Tanh", gate));

    /// <summary>
    /// The joint attention: video q / k / v (q / k RMS-normed per head, then rotated), text q / k / v from the caption stream (q / k
    /// RMS-normed per head), one attention over [video; text] with the padded text keys masked; returns the video and text rows [·, H·d].
    /// </summary>
    private (Value Video, Value? Text) Attend(Value video, Value text, string p, bool last)
    {
        int d = _hp.HiddenSize;
        var q = Rotate(_b.RmsNorm(Heads(Linear(video, p + ".to_q"), _videoRows), _b.Weight(p + ".norm_q.weight"), AttentionNormEps));
        var k = Rotate(_b.RmsNorm(Heads(Linear(video, p + ".to_k"), _videoRows), _b.Weight(p + ".norm_k.weight"), AttentionNormEps));
        var v = Heads(Linear(video, p + ".to_v"), _videoRows);
        var tq = _b.RmsNorm(Heads(Linear(text, p + ".add_q_proj"), _textRows), _b.Weight(p + ".norm_added_q.weight"), AttentionNormEps);
        var tk = _b.RmsNorm(Heads(Linear(text, p + ".add_k_proj"), _textRows), _b.Weight(p + ".norm_added_k.weight"), AttentionNormEps);
        var tv = Heads(Linear(text, p + ".add_v_proj"), _textRows);
        if (last)
        {
            // The last block's text outputs are unused: only the video rows query.
            var videoOnly = _b.Emit1("Attention", [q, _b.Concat(0, k, tk), _b.Concat(0, v, tv), _keyBias],
                Attributes.From(("scale", 1f / MathF.Sqrt(_hp.HeadDim)), ("causal", false), (StandardOps.F16ProductsAttribute, true)));
            return (_b.Reshape(videoOnly, _videoRows, d), null);
        }

        var attended = _b.Emit1("Attention", [_b.Concat(0, q, tq), _b.Concat(0, k, tk), _b.Concat(0, v, tv), _keyBias],
            Attributes.From(("scale", 1f / MathF.Sqrt(_hp.HeadDim)), ("causal", false), (StandardOps.F16ProductsAttribute, true)));
        var rows = _b.Reshape(attended, _videoRows + _textRows, d);
        return (_b.Slice(rows, 0, 0, _videoRows), _b.Slice(rows, 0, _videoRows, _textRows));
    }

    /// <summary>
    /// The rotation tables cos / sin [N, H, d/2, 1]: angle (token, head, pair) = Σₐ position(token, a) · pos_frequencies[a, head, pair]
    /// over the axes (frame, row, column); frames at their index, rows and columns at the centres of a grid scaled to the base area.
    /// </summary>
    private void DeclareRope()
    {
        int pairs = _hp.HeadDim / 2;
        double scale = Math.Sqrt(RopeTargetArea / (_rows * _columns));
        var rows = Centers(-_rows * scale / 2, _rows * scale / 2, (int)_rows);
        var columns = Centers(-_columns * scale / 2, _columns * scale / 2, (int)_columns);
        var positions = new float[_videoRows * 3];
        for (int t = 0; t < _videoRows; t++)
        {
            long frame = t / (_rows * _columns);
            long row = t / _columns % _rows;
            long column = t % _columns;
            positions[t * 3] = frame;
            positions[t * 3 + 1] = rows[row];
            positions[t * 3 + 2] = columns[column];
        }

        var coords = _b.Constant("rope_positions", DataType.F32, new Shape(_videoRows, 3), MemoryMarshal.AsBytes(positions.AsSpan()).ToArray());
        // MatMul takes the matrix as [output, input] rows: pos_frequencies [3, H·d/2] transposed.
        long width = (long)_hp.HeadCount * pairs;
        var frequencies = _b.Contiguous(_b.Permute(_b.Reshape(_b.Weight(P + "pos_frequencies"), 3, width), 1, 0));
        var angles = _b.MatMul(coords, frequencies);
        _cos = _b.Reshape(_b.Unary("Cos", angles), _videoRows, _hp.HeadCount, pairs, 1);
        _sin = _b.Reshape(_b.Unary("Sin", angles), _videoRows, _hp.HeadCount, pairs, 1);
    }

    /// <summary>Midpoints of torch.linspace(start, stop, count + 1) in f32 (torch fills the second half from the end).</summary>
    private static float[] Centers(double start, double stop, int count)
    {
        int points = count + 1;
        float from = (float)start;
        float to = (float)stop;
        float step = (to - from) / (points - 1);
        int halfway = points / 2;
        var edges = new float[points];
        for (int i = 0; i < points; i++)
        {
            edges[i] = i < halfway ? from + step * i : to - step * (points - 1 - i);
        }

        var centers = new float[count];
        for (int i = 0; i < count; i++)
        {
            centers[i] = (edges[i] + edges[i + 1]) / 2;
        }

        return centers;
    }

    /// <summary>Rotates the interleaved pairs of heads [N, H, d].</summary>
    private Value Rotate(Value x)
    {
        int pairs = _hp.HeadDim / 2;
        var split = _b.Reshape(x, _videoRows, _hp.HeadCount, pairs, 2);
        var real = _b.Slice(split, 3, 0, 1);
        var imaginary = _b.Slice(split, 3, 1, 1);
        var rotatedReal = _b.Sub(_b.Mul(real, _cos), _b.Mul(imaginary, _sin));
        var rotatedImaginary = _b.Add(_b.Mul(real, _sin), _b.Mul(imaginary, _cos));
        return _b.Reshape(_b.Concat(3, rotatedReal, rotatedImaginary), _videoRows, _hp.HeadCount, _hp.HeadDim);
    }

    /// <summary>The SwiGLU feed-forward: <c>net.0.proj</c> gives [hidden | gate], hidden · SiLU(gate) goes through <c>net.2</c>.</summary>
    private Value FeedForward(Value x, string p)
    {
        var projected = Linear(x, p + ".net.0.proj");
        long inner = projected.Shape[1].Fixed / 2;
        var hidden = _b.Mul(_b.Slice(projected, 1, 0, inner), _b.Silu(_b.Slice(projected, 1, inner, inner)));
        return Linear(hidden, p + ".net.2");
    }

    private Value Heads(Value x, int rows) => _b.Reshape(_b.Contiguous(x), rows, _hp.HeadCount, _hp.HeadDim);

    private Value Chunk(Value modulation, int index, int width) => _b.Slice(modulation, 1, (long)index * width, width);

    private Value Linear(Value x, string module) => _b.Linear(x, module + ".weight", _b.HasWeight(module + ".bias") ? module + ".bias" : null);

    /// <summary>The sinusoidal embedding of values [1] into 256 channels, cosines first (diffusers' <c>Timesteps(256, flip_sin_to_cos=True, 0)</c>).</summary>
    private Value Sinusoids(Value values)
    {
        int half = FrequencyChannels / 2;
        var frequencies = new float[half];
        for (int i = 0; i < half; i++)
        {
            frequencies[i] = (float)Math.Exp(-Math.Log(10000) * i / half);
        }

        var table = _b.Constant("time_frequencies", DataType.F32, new Shape(1, half), MemoryMarshal.AsBytes(frequencies.AsSpan()).ToArray());
        var arguments = _b.Mul(_b.Reshape(values, 1, 1), table);
        return _b.Concat(1, _b.Unary("Cos", arguments), _b.Unary("Sin", arguments));
    }

    /// <summary>Latents [C, T, h, w] → patch rows [T · h/p · w/p, C·p·p], features ordered (channel, row in patch, column in patch).</summary>
    private Value Patchify(Value latent)
    {
        int p = _hp.PatchSize;
        int c = _hp.LatentChannels;
        var split = _b.Reshape(latent, c, _frames, _rows, p, _columns, p);
        var ordered = _b.Contiguous(_b.Permute(split, 1, 2, 4, 0, 3, 5));
        return _b.Reshape(ordered, _videoRows, (long)c * p * p);
    }

    /// <summary>Output rows [tokens, p·p·C] with features ordered (row in patch, column in patch, channel) → latents [C, T, h, w].</summary>
    private Value Unpatchify(Value patches)
    {
        int p = _hp.PatchSize;
        int c = _hp.OutChannels;
        var split = _b.Reshape(patches, _frames, _rows, _columns, p, p, c);
        var ordered = _b.Contiguous(_b.Permute(split, 5, 0, 1, 3, 2, 4));
        return _b.Reshape(ordered, c, _frames, _rows * p, _columns * p);
    }
}
