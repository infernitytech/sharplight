using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.VideoGeneration;

namespace Sharplight.Architectures;

/// <summary>
/// Builds the graphs of the MiniMax H3 video VAE (diffusers <c>AutoencoderKLMiniMaxH3</c>) for one spatial tile: the causal 3-D CNN
/// encoder of one frame (<see cref="VideoDiffusionGraphs.VaeEncodeFrame"/>) or one clip of <see cref="MiniMaxH3VideoVaeHyperParameters.ClipLength"/>
/// frames (<see cref="VideoDiffusionGraphs.VaeEncodeClip"/>), and the ViT decoder of one chunk of latent frames
/// (<see cref="VideoDiffusionGraphs.VaeDecodeClip"/>). The clip chunking, the spatial tiling and their blends, the posterior sampling and
/// the clamp run on the host (<see cref="MiniMaxH3VideoVae"/>).
/// </summary>
/// <remarks>
/// <para>
/// Encoder: activations are frames-as-batch [T, C, H, W]. A causal 3-D convolution (3 time taps, two zero frames before the clip)
/// is one 2-D convolution over the frame windows stacked along the channels (the importer folds the time taps into the input
/// channels, <c>Conv3dKernels</c>), with reflect padding of 1 pixel; a temporal stride of 2 keeps every other window. Spatial
/// downsampling reflect-pads one pixel at the bottom and right and convolves with stride 2 and no further padding. Group norms are
/// per frame (the frames are the batch). The input is ImageNet-normalized pixels; the output is the posterior's moments.
/// </para>
/// <para>
/// Decoder: one token per latent voxel ((t, h, w) order) after the latent un-normalization (· std + mean) and <c>post_quant_conv</c>,
/// then the register tokens and one zero token; blocks of RMS norm, attention (per-head RMS norms on queries and keys, rotary
/// positions over the first 6 · F channels of each head from coordinates normalized to [−1, 1) per axis, the suffix tokens at 0) and
/// a SwiGLU feed-forward, both residual branches scaled per channel; a layer norm and the patch projection expand every token into
/// a pt × p × p block of RGB pixels, ImageNet un-normalized (not clamped: the host blends overlaps first).
/// </para>
/// <para>
/// Canonical weights under <c>vae.</c> (the original names of Comfy-Org's single file): <c>encoder.conv_in</c>,
/// <c>encoder.down.{i}.block.{j}.{norm1,conv1,norm2,conv2,nin_shortcut}</c>, <c>encoder.down.{i}.downsample.conv</c>,
/// <c>encoder.norm_out</c>, <c>encoder.conv_out</c>, <c>quant_conv</c> (convolutions [O, kt·C, kh, kw], time-tap-major);
/// <c>post_quant_conv.weight</c> [z, z]; <c>decoder.x_embedder</c>, <c>decoder.register_tokens</c> [R, D],
/// <c>decoder.transformer_blocks.{i}.{norm1, attn.to_q, attn.to_k, attn.to_v, attn.to_out, scale1, norm2, ff.w1 ([gate; value]), ff.w2,
/// scale2}</c>, <c>decoder.norm_out</c>, <c>decoder.proj_out</c>.
/// </para>
/// </remarks>
internal sealed class MiniMaxH3VideoVaeGraphBuilder
{
    /// <summary>ImageNet's per-channel mean, the VAE's pixel convention.</summary>
    public static readonly float[] PixelMean = [0.485f, 0.456f, 0.406f];

    /// <summary>ImageNet's per-channel standard deviation.</summary>
    public static readonly float[] PixelStd = [0.229f, 0.224f, 0.225f];

    private const string P = "vae.";

    private readonly GraphBuilder _b;
    private readonly MiniMaxH3VideoVaeHyperParameters _hp;
    private Value? _cos;
    private Value? _sin;

    private MiniMaxH3VideoVaeGraphBuilder(string name, Func<string, WeightInfo?> weights, MiniMaxH3VideoVaeHyperParameters hp)
    {
        _b = new GraphBuilder(name, weights);
        _hp = hp;
    }

    /// <summary>
    /// The encoder of one tile: <paramref name="frames"/> = 1 builds <see cref="VideoDiffusionGraphs.VaeEncodeFrame"/> (input
    /// <see cref="VideoDiffusionGraphs.Image"/> f32 [3, H, W]), otherwise <see cref="VideoDiffusionGraphs.VaeEncodeClip"/> (input
    /// <see cref="VideoDiffusionGraphs.Frames"/> f32 [3, F, H, W]); pixels in [0, 1]. Output <see cref="VideoDiffusionGraphs.Moments"/> f32
    /// [2z, T, h, w]: the posterior mean, then its log-variance (before the latent normalization).
    /// </summary>
    /// <param name="weights">Canonical weight lookup.</param>
    /// <param name="hp">The VAE hyper-parameters.</param>
    /// <param name="frames">Frames of the clip (1 or <see cref="MiniMaxH3VideoVaeHyperParameters.ClipLength"/>).</param>
    /// <param name="height">Tile height in pixels.</param>
    /// <param name="width">Tile width in pixels.</param>
    public static ComputeGraph BuildEncoder(Func<string, WeightInfo?> weights, MiniMaxH3VideoVaeHyperParameters hp, int frames, long height, long width)
        => new MiniMaxH3VideoVaeGraphBuilder(frames == 1 ? VideoDiffusionGraphs.VaeEncodeFrame : VideoDiffusionGraphs.VaeEncodeClip, weights, hp)
            .Encoder(frames, height, width);

    /// <summary>
    /// The decoder of one tile of one chunk (<see cref="VideoDiffusionGraphs.VaeDecodeClip"/>): input <see cref="VideoDiffusionGraphs.Latent"/>
    /// f32 [z, T, h, w] in the transformer's normalized space, output <see cref="VideoDiffusionGraphs.Frames"/> f32 [T · pt, 3, h · p, w · p]
    /// (RGB with 0..1 as the visible range, not clamped).
    /// </summary>
    /// <param name="weights">Canonical weight lookup.</param>
    /// <param name="hp">The VAE hyper-parameters.</param>
    /// <param name="latentFrames">Latent frames of the chunk (<see cref="MiniMaxH3VideoVae.DecodeLatentFrames"/>).</param>
    /// <param name="latentHeight">Tile height in latent pixels.</param>
    /// <param name="latentWidth">Tile width in latent pixels.</param>
    public static ComputeGraph BuildDecoder(Func<string, WeightInfo?> weights, MiniMaxH3VideoVaeHyperParameters hp, int latentFrames, long latentHeight, long latentWidth)
        => new MiniMaxH3VideoVaeGraphBuilder(VideoDiffusionGraphs.VaeDecodeClip, weights, hp).Decoder(latentFrames, latentHeight, latentWidth);

    private ComputeGraph Encoder(int frames, long height, long width)
    {
        Value x;
        if (frames == 1)
        {
            x = _b.Reshape(_b.Input(VideoDiffusionGraphs.Image, InputRole.Media, DataType.F32, new Shape(3, height, width)), 1, 3, height, width);
        }
        else
        {
            var video = _b.Input(VideoDiffusionGraphs.Frames, InputRole.Media, DataType.F32, new Shape(3, frames, height, width));
            x = _b.Contiguous(_b.Permute(video, 1, 0, 2, 3));
        }

        x = _b.Mul(_b.Sub(x, Constant("pixel_mean", PixelMean, 1, 3, 1, 1)), Constant("pixel_inv_std", [.. PixelStd.Select(s => 1f / s)], 1, 3, 1, 1));
        x = CausalConv(x, P + "encoder.conv_in", reflectPad: 1);
        for (int i = 0; i < _hp.BlockChannels.Length; i++)
        {
            using var _ = _b.Group($"down.{i}");
            string level = $"{P}encoder.down.{i}";
            for (int j = 0; j < _hp.LayersPerBlock; j++)
            {
                x = ResidualBlock(x, $"{level}.block.{j}");
            }

            int temporal = _hp.TemporalFactors[i];
            int spatial = _hp.SpatialFactors[i];
            if (temporal * spatial > 1)
            {
                if (spatial == 2)
                {
                    x = ReflectPad(x, 0, 1);
                }

                x = CausalConv(x, level + ".downsample.conv", reflectPad: 0, temporalStride: temporal, spatialStride: spatial);
            }
        }

        x = _b.Silu(GroupNorm(x, P + "encoder.norm_out"));
        x = CausalConv(x, P + "encoder.conv_out", reflectPad: 1);
        x = CausalConv(x, P + "quant_conv", reflectPad: 0);
        _b.Output(VideoDiffusionGraphs.Moments, _b.Contiguous(_b.Permute(x, 1, 0, 2, 3)));
        return _b.Build();
    }

    private ComputeGraph Decoder(int latentFrames, long latentHeight, long latentWidth)
    {
        int z = _hp.LatentChannels;
        int d = _hp.DecoderDim;
        long tokens = latentFrames * latentHeight * latentWidth;
        long rows = tokens + _hp.RegisterTokens + 1;
        var latent = _b.Input(VideoDiffusionGraphs.Latent, InputRole.Other, DataType.F32, new Shape(z, latentFrames, latentHeight, latentWidth));
        // The pipeline's un-normalization: latents · std + mean per channel.
        var x = _b.Add(_b.Mul(latent, Constant("latents_std", _hp.LatentsStd, z, 1, 1, 1)), Constant("latents_mean", _hp.LatentsMean, z, 1, 1, 1));
        x = _b.Reshape(_b.Contiguous(_b.Permute(x, 1, 2, 3, 0)), tokens, z);
        x = _b.Linear(x, P + "post_quant_conv.weight", P + "post_quant_conv.bias");
        x = _b.Linear(x, P + "decoder.x_embedder.weight", P + "decoder.x_embedder.bias");
        var registers = _b.Reshape(_b.Weight(P + "decoder.register_tokens"), _hp.RegisterTokens, d);
        x = _b.Concat(0, x, registers, _b.Scale(_b.Slice(x, 0, 0, 1), 0f));
        DeclareRotation(latentFrames, latentHeight, latentWidth, rows);
        for (int i = 0; i < _hp.DecoderLayers; i++)
        {
            using var _ = _b.Group($"block.{i}");
            string p = $"{P}decoder.transformer_blocks.{i}.";
            var h = _b.RmsNorm(x, _b.Weight(p + "norm1.weight"), _hp.DecoderNormEps);
            x = _b.Add(x, _b.Mul(Attention(h, rows, p + "attn."), _b.Weight(p + "scale1")));
            h = _b.RmsNorm(x, _b.Weight(p + "norm2.weight"), _hp.DecoderNormEps);
            x = _b.Add(x, _b.Mul(FeedForward(h, p + "ff."), _b.Weight(p + "scale2")));
        }

        x = _b.LayerNormModule(_b.Slice(x, 0, 0, tokens), P + "decoder.norm_out", _hp.DecoderNormEps);
        x = _b.Linear(x, P + "decoder.proj_out.weight", P + "decoder.proj_out.bias");

        // Token (t, h, w) → pixels: [T, h, w, 3, pt, p, p] → [T · pt, 3, h · p, w · p].
        int pt = _hp.TemporalDownscale;
        int ps = _hp.SpatialDownscale;
        var blocks = _b.Reshape(x, latentFrames, latentHeight, latentWidth, 3, pt, (long)ps * ps);
        var byFrame = _b.Contiguous(_b.Permute(blocks, 0, 4, 3, 1, 2, 5));
        var split = _b.Reshape(byFrame, (long)latentFrames * pt * 3 * latentHeight, latentWidth, ps, ps);
        var pixels = _b.Reshape(_b.Contiguous(_b.Permute(split, 0, 2, 1, 3)), (long)latentFrames * pt, 3, latentHeight * ps, latentWidth * ps);
        pixels = _b.Add(_b.Mul(pixels, Constant("pixel_std", PixelStd, 1, 3, 1, 1)), Constant("pixel_mean", PixelMean, 1, 3, 1, 1));
        _b.Output(VideoDiffusionGraphs.Frames, pixels);
        return _b.Build();
    }

    /// <summary>
    /// A causal 3-D convolution of frames [T, C, H, W]: reflect padding of <paramref name="reflectPad"/> pixels on every side, the
    /// kernel's kt − 1 zero frames before the first, and a temporal stride of 1 or 2 (every other frame window).
    /// </summary>
    private Value CausalConv(Value x, string prefix, long reflectPad, int temporalStride = 1, long spatialStride = 1)
    {
        var weight = _b.Weight(prefix + ".weight");
        long frames = x.Shape[0].Fixed;
        long channels = x.Shape[1].Fixed;
        long taps = weight.Shape[1].Fixed / channels;
        if (reflectPad > 0)
        {
            x = ReflectPad(x, reflectPad, reflectPad);
        }

        Value window = x;
        if (taps > 1)
        {
            var zero = _b.Scale(_b.Slice(x, 0, 0, 1), 0f);
            var parts = new List<Value>();
            for (int j = 0; j < taps - 1; j++)
            {
                parts.Add(zero);
            }

            parts.Add(x);
            long padded = frames + taps - 1;
            long outputs = (padded - taps) / temporalStride + 1;
            if (temporalStride > 1)
            {
                // One more zero frame so that every tap's strided run of frames fits; only discarded positions read it.
                parts.Add(zero);
            }

            var full = _b.Concat(0, [.. parts]);
            var shape = x.Shape;
            var taken = new Value[taps];
            for (int j = 0; j < taps; j++)
            {
                if (temporalStride == 1)
                {
                    taken[j] = _b.Slice(full, 0, j, frames);
                    continue;
                }

                var run = _b.Reshape(_b.Slice(full, 0, j, outputs * temporalStride), outputs, temporalStride, channels * shape[2].Fixed * shape[3].Fixed);
                taken[j] = _b.Reshape(_b.Slice(run, 1, 0, 1), outputs, channels, shape[2].Fixed, shape[3].Fixed);
            }

            window = _b.Concat(1, taken);
        }

        var attributes = Attributes.From(("strides", new[] { spatialStride, spatialStride }), ("pads", new[] { 0L, 0L, 0L, 0L }));
        var bias = _b.TryWeight(prefix + ".bias");
        return _b.Emit1("Conv", bias is null ? [window, weight] : [window, weight, bias], attributes);
    }

    /// <summary>Reflect padding of frames [T, C, H, W]: <paramref name="before"/> pixels at the top / left, <paramref name="after"/> at the bottom / right.</summary>
    private Value ReflectPad(Value x, long before, long after)
        => _b.Emit1("Pad", [x], Attributes.From(("pads", new long[] { 0, 0, before, before, 0, 0, after, after }), ("mode", "reflect"), ("value", 0f)));

    private Value GroupNorm(Value x, string prefix) => DiffusionBlocks.GroupNorm(_b, x, prefix, _hp.Groups, _hp.NormEps);

    private Value ResidualBlock(Value x, string prefix)
    {
        var h = CausalConv(_b.Silu(GroupNorm(x, prefix + ".norm1")), prefix + ".conv1", reflectPad: 1);
        h = CausalConv(_b.Silu(GroupNorm(h, prefix + ".norm2")), prefix + ".conv2", reflectPad: 1);
        var shortcut = _b.HasWeight(prefix + ".nin_shortcut.weight") ? CausalConv(x, prefix + ".nin_shortcut", reflectPad: 0) : x;
        return _b.Add(shortcut, h);
    }

    /// <summary>
    /// The rotation tables [rows, 1, 6 · F] as constants: per token the angles 2π · coordinate · frequency of the axes t, h, w (coordinates
    /// 2 · (i + 0.5) / size − 1), twice; the suffix tokens sit at 0. The sine table carries the sign of the first half (rotate_half).
    /// </summary>
    private void DeclareRotation(int frames, long height, long width, long rows)
    {
        int f = _hp.RopeFrequencies;
        if (6 * f > _hp.DecoderHeadDim)
        {
            throw new InvalidDataException($"MiniMax H3 video VAE: {f} rotary frequencies per axis rotate {6 * f} channels, more than the head width {_hp.DecoderHeadDim}.");
        }

        var frequencies = new double[f];
        for (int i = 0; i < f; i++)
        {
            frequencies[i] = 1.0 / Math.Pow(_hp.RopeTheta, (double)i / f);
        }

        int width6 = 6 * f;
        var cos = new float[rows * width6];
        var sin = new float[rows * width6];
        for (long r = 0; r < rows; r++)
        {
            var span = cos.AsSpan((int)(r * width6), width6);
            span.Fill(1f);
        }

        long[] sizes = [frames, height, width];
        long token = 0;
        for (long t = 0; t < frames; t++)
        {
            for (long y = 0; y < height; y++)
            {
                for (long x = 0; x < width; x++, token++)
                {
                    long[] index = [t, y, x];
                    for (int axis = 0; axis < 3; axis++)
                    {
                        // As the reference: float32 coordinates, angles 2π · coordinate · frequency.
                        float coordinate = (2f * ((index[axis] + 0.5f) / sizes[axis])) - 1f;
                        for (int k = 0; k < f; k++)
                        {
                            float angle = (float)(2.0 * Math.PI) * coordinate * (float)frequencies[k];
                            int column = (axis * f) + k;
                            long at = (token * width6) + column;
                            cos[at] = MathF.Cos(angle);
                            cos[at + (3 * f)] = cos[at];
                            sin[at] = -MathF.Sin(angle);
                            sin[at + (3 * f)] = MathF.Sin(angle);
                        }
                    }
                }
            }
        }

        _cos = _b.Constant("rope_cos", new Shape(rows, 1, width6), cos);
        _sin = _b.Constant("rope_sin", new Shape(rows, 1, width6), sin);
    }

    /// <summary>Rotates the first 6 · F channels of every head [rows, heads, head dim].</summary>
    private Value Rotate(Value heads)
    {
        int rotated = 6 * _hp.RopeFrequencies;
        int half = rotated / 2;
        var swapped = _b.Concat(2, _b.Slice(heads, 2, half, half), _b.Slice(heads, 2, 0, half));
        var turned = _b.Add(_b.Mul(_b.Slice(heads, 2, 0, rotated), _cos!), _b.Mul(swapped, _sin!));
        return rotated == _hp.DecoderHeadDim ? turned : _b.Concat(2, turned, _b.Slice(heads, 2, rotated, _hp.DecoderHeadDim - rotated));
    }

    private Value Attention(Value x, long rows, string p)
    {
        Value Heads(string name) => _b.Reshape(_b.Linear(x, p + name + ".weight", p + name + ".bias"), rows, _hp.DecoderHeads, _hp.DecoderHeadDim);
        var q = Rotate(_b.RmsNorm(Heads("to_q"), null, _hp.DecoderNormEps));
        var k = Rotate(_b.RmsNorm(Heads("to_k"), null, _hp.DecoderNormEps));
        var v = Heads("to_v");
        var attended = _b.Emit1("Attention", [q, k, v], Attributes.From(("scale", 1f / MathF.Sqrt(_hp.DecoderHeadDim)), ("causal", false)));
        return _b.Linear(_b.Reshape(attended, rows, _hp.DecoderDim), p + "to_out.weight", p + "to_out.bias");
    }

    /// <summary>The SwiGLU feed-forward w2(silu(gate) · value) over the fused [gate; value] projection <c>w1</c>.</summary>
    private Value FeedForward(Value x, string p)
    {
        int ffn = _hp.DecoderFfnDim;
        var fused = _b.Linear(x, p + "w1.weight", p + "w1.bias");
        var hidden = _b.Mul(_b.Silu(_b.Slice(fused, 1, 0, ffn)), _b.Slice(fused, 1, ffn, ffn));
        return _b.Linear(hidden, p + "w2.weight", p + "w2.bias");
    }

    private Value Constant(string name, float[] values, params long[] shape)
        => _b.Constant(name, DataType.F32, new Shape(shape.Select(d => (Dim)d)), MemoryMarshal.AsBytes(values.AsSpan()).ToArray());
}
