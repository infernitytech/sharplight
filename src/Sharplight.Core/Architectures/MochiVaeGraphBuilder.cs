using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.VideoGeneration;

namespace Sharplight.Architectures;

/// <summary>
/// Builds the decoder of a Mochi VAE (<c>AutoencoderKLMochi</c>) as the streamed pair <see cref="VideoDiffusionGraphs.VaeDecodeFirst"/> /
/// <see cref="VideoDiffusionGraphs.VaeDecodeNext"/>. The decoder is strictly causal (group norms per frame, causal 3-D convolutions,
/// up-sampling by a per-frame linear projection and depth-to-space), so decoding latent frame by latent frame with the convolutions'
/// last two input frames carried between chunks equals diffusers' one-shot decode. Activations are frames-as-batch [n, C, H, W]; a causal
/// convolution is one 2-D convolution over the frame windows stacked along the channels, with replicate padding in space and, before the
/// first frame, the first frame repeated (diffusers' <c>pad_mode="replicate"</c>). The graph undoes the latent normalization
/// (z · std / scaling + mean per channel), drops the first temporal-compression − 1 decoded frames (first chunk) and scales the clamped
/// frames to [0, 1].
/// </summary>
/// <remarks>
/// Canonical weights (diffusers names under <c>vae.</c>): <c>decoder.conv_in.weight</c> [O, C, 1, 1] and bias; per residual block
/// <c>{block}.resnets.{r}.norm1|norm2.norm_layer.weight|bias</c>, <c>{block}.resnets.{r}.conv1|conv2.conv.weight</c> [O, 3·C, 3, 3] (time taps
/// folded into the input channels) and bias for the blocks <c>decoder.block_in</c>, <c>decoder.up_blocks.{i}</c>, <c>decoder.block_out</c>;
/// <c>decoder.up_blocks.{i}.proj.weight</c> [C'·st·s·s, C, 1, 1] and <c>decoder.proj_out.weight</c> [3, C, 1, 1] (linears as 1×1 kernels)
/// with biases.
/// </remarks>
internal sealed class MochiVaeGraphBuilder
{
    private const string P = "vae.decoder.";
    private const float Eps = 1e-5f;
    private const int Groups = 32;

    /// <summary>The stacked convolution input of one frame group stays below this many bytes.</summary>
    private const long ChunkBytes = 1L << 30;

    private readonly GraphBuilder _b;
    private readonly bool _first;

    private MochiVaeGraphBuilder(Func<string, WeightInfo?> weights, bool first)
    {
        _b = new GraphBuilder(first ? VideoDiffusionGraphs.VaeDecodeFirst : VideoDiffusionGraphs.VaeDecodeNext, weights);
        _first = first;
    }

    /// <summary>Latent frames per decoded chunk (every chunk, the first included: the decode does not depend on the chunking).</summary>
    public const int ChunkFrames = 1;

    /// <summary>Builds the decoder graph of one chunk.</summary>
    /// <param name="weights">Canonical weight lookup.</param>
    /// <param name="latentsMean">Per-channel latent mean.</param>
    /// <param name="latentsStd">Per-channel latent standard deviation.</param>
    /// <param name="scalingFactor">The latent scaling factor.</param>
    /// <param name="temporalExpansions">Temporal expansion of the up blocks in encoder order (Mochi: 1, 2, 3; the decoder runs them reversed).</param>
    /// <param name="spatialExpansions">Spatial expansion of the up blocks in encoder order (Mochi: 2, 2, 2).</param>
    /// <param name="chunkFrames">Latent frames of the chunk.</param>
    /// <param name="latentHeight">Latent height.</param>
    /// <param name="latentWidth">Latent width.</param>
    /// <param name="first">The first chunk (no cache inputs, leading frames dropped) or a further one.</param>
    public static ComputeGraph BuildDecoder(Func<string, WeightInfo?> weights, float[] latentsMean, float[] latentsStd, float scalingFactor,
        int[] temporalExpansions, int[] spatialExpansions, long chunkFrames, long latentHeight, long latentWidth, bool first)
        => new MochiVaeGraphBuilder(weights, first).Decoder(latentsMean, latentsStd, scalingFactor, temporalExpansions, spatialExpansions, chunkFrames, latentHeight,
            latentWidth);

    private ComputeGraph Decoder(float[] mean, float[] std, float scalingFactor, int[] temporalExpansions, int[] spatialExpansions, long frames, long height,
        long width)
    {
        int channels = mean.Length;
        var latent = _b.Input(VideoDiffusionGraphs.Latent, InputRole.Other, DataType.F32, new Shape(channels, frames, height, width));
        var scale = new float[channels];
        for (int c = 0; c < channels; c++)
        {
            scale[c] = std[c] / scalingFactor;
        }

        var x = _b.Contiguous(_b.Permute(latent, 1, 0, 2, 3));
        x = _b.Add(_b.Mul(x, Constant("latents_scale", scale, channels)), Constant("latents_mean", mean, channels));
        x = Conv1x1(x, P + "conv_in");
        using (_b.Group("block_in"))
        {
            x = ResidualBlocks(x, P + "block_in");
        }

        for (int i = 0; _b.HasWeight($"{P}up_blocks.{i}.proj.weight"); i++)
        {
            using var _ = _b.Group($"up.{i}");
            string p = $"{P}up_blocks.{i}";
            x = ResidualBlocks(x, p);
            int level = temporalExpansions.Length - 1 - i;
            x = DepthToSpace(Conv1x1(x, p + ".proj"), temporalExpansions[level], spatialExpansions[level]);
        }

        using (_b.Group("block_out"))
        {
            x = ResidualBlocks(x, P + "block_out");
        }

        x = Conv1x1(_b.Silu(x), P + "proj_out");
        int compression = temporalExpansions.Aggregate(1, (a, b) => a * b);
        long decoded = x.Shape[0].Fixed;
        if (_first && decoded >= compression)
        {
            // diffusers drops the first temporal-compression − 1 frames of the decoded video.
            x = _b.Slice(x, 0, compression - 1, decoded - (compression - 1));
        }

        var clamped = _b.Emit1("Clip", [x], Attributes.From(("min", -1f), ("max", 1f)));
        _b.Output(VideoDiffusionGraphs.Frames, _b.Scale(clamped, 0.5f, 0.5f));
        return _b.Build();
    }

    private Value Constant(string name, float[] values, int channels)
        => _b.Constant(name, DataType.F32, new Shape(1, channels, 1, 1), MemoryMarshal.AsBytes(values.AsSpan()).ToArray());

    /// <summary>The residual blocks <c>{prefix}.resnets.{r}</c>: per-frame group norm, SiLU, causal conv, twice, plus the input.</summary>
    private Value ResidualBlocks(Value x, string prefix)
    {
        for (int r = 0; _b.HasWeight($"{prefix}.resnets.{r}.conv1.conv.weight"); r++)
        {
            string p = $"{prefix}.resnets.{r}";
            var h = CausalConv(_b.Silu(DiffusionBlocks.GroupNorm(_b, x, p + ".norm1.norm_layer", Groups, Eps)), p + ".conv1");
            h = CausalConv(_b.Silu(DiffusionBlocks.GroupNorm(_b, h, p + ".norm2.norm_layer", Groups, Eps)), p + ".conv2");
            x = _b.Add(h, x);
        }

        return x;
    }

    /// <summary>
    /// <c>MochiUpBlock3D</c>'s rearrangement of the projected channels (C', st, sh, sw): frames [n, C'·st·s·s, H, W] → [n·st, C', H·s, W·s].
    /// </summary>
    private Value DepthToSpace(Value x, int temporal, int spatial)
    {
        long n = x.Shape[0].Fixed;
        long height = x.Shape[2].Fixed;
        long width = x.Shape[3].Fixed;
        long perFrame = x.Shape[1].Fixed / temporal;
        long outputs = perFrame / (spatial * spatial);
        // [n, C', st, s·s·H·W] → [n, st, C', s·s·H·W]: the st frames of each frame next to each other.
        var frameMajor = _b.Contiguous(_b.Permute(_b.Reshape(x, n, outputs, temporal, spatial * spatial * height * width), 0, 2, 1, 3));
        var split = _b.Reshape(frameMajor, n * temporal, outputs, spatial, spatial, height, width);
        var interleaved = _b.Contiguous(_b.Permute(split, 0, 1, 4, 2, 5, 3));
        return _b.Reshape(interleaved, n * temporal, outputs, height * spatial, width * spatial);
    }

    /// <summary>A per-frame linear over the channels as a 1×1 convolution.</summary>
    private Value Conv1x1(Value x, string prefix)
    {
        var weight = _b.Weight(prefix + ".weight");
        var bias = _b.TryWeight(prefix + ".bias");
        var attributes = Attributes.From(("strides", new[] { 1L, 1L }), ("pads", new[] { 0L, 0L, 0L, 0L }));
        return _b.Emit1("Conv", bias is null ? [x, weight] : [x, weight, bias], attributes);
    }

    /// <summary>
    /// <c>CogVideoXCausalConv3d</c> with <c>pad_mode="replicate"</c>: the kt − 1 frames before the chunk are its first frame repeated (first
    /// chunk) or the cache input of the previous chunk, whose last kt − 1 frames are the cache output; the windows of kt frames are stacked
    /// along the channels (time-tap-major) for the folded 2-D kernel, padded by edge replication in space, in groups of frames so the
    /// stacked windows of one group exist at a time.
    /// </summary>
    private Value CausalConv(Value x, string module)
    {
        string prefix = module + ".conv";
        var weight = _b.Weight(prefix + ".weight");
        var bias = _b.TryWeight(prefix + ".bias");
        long frames = x.Shape[0].Fixed;
        long channels = x.Shape[1].Fixed;
        long height = x.Shape[2].Fixed;
        long width = x.Shape[3].Fixed;
        long taps = weight.Shape[1].Fixed / channels;
        long half = weight.Shape[2].Fixed / 2;
        string cacheName = module["vae.".Length..];
        Value padded;
        if (_first)
        {
            var first = _b.Slice(x, 0, 0, 1);
            padded = _b.Concat(0, [.. Enumerable.Repeat(first, (int)(taps - 1)), x]);
        }
        else
        {
            var cache = _b.Input(VideoDiffusionGraphs.CacheInPrefix + cacheName, InputRole.Other, DataType.F32, new Shape(taps - 1, channels, height, width));
            padded = _b.Concat(0, cache, x);
        }

        _b.Output(VideoDiffusionGraphs.CacheOutPrefix + cacheName, _b.Contiguous(_b.Slice(padded, 0, frames, taps - 1)));
        long frameBytes = taps * channels * (height + 2 * half) * (width + 2 * half) * sizeof(float);
        long group = Math.Clamp(ChunkBytes / Math.Max(1, frameBytes), 1, frames);
        var outputs = new List<Value>();
        var attributes = Attributes.From(("strides", new[] { 1L, 1L }), ("pads", new[] { 0L, 0L, 0L, 0L }));
        var padding = Attributes.From(("pads", new long[] { 0, 0, half, half, 0, 0, half, half }), ("mode", "edge"));
        for (long start = 0; start < frames; start += group)
        {
            long count = Math.Min(group, frames - start);
            var windows = new Value[taps];
            for (int j = 0; j < taps; j++)
            {
                windows[j] = _b.Slice(padded, 0, start + j, count);
            }

            var input = taps == 1 ? windows[0] : _b.Concat(1, windows);
            if (outputs.Count > 0)
            {
                input = _b.After(input, outputs[^1]);
            }

            if (half > 0)
            {
                input = _b.Emit1("Pad", [input], padding);
            }

            outputs.Add(_b.Emit1("Conv", bias is null ? [input, weight] : [input, weight, bias], attributes));
        }

        while (outputs.Count > 1)
        {
            outputs = [.. outputs.Chunk(64).Select(chunk => chunk.Length == 1 ? chunk[0] : _b.Concat(0, chunk))];
        }

        return outputs[0];
    }
}
