using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.VideoGeneration;

namespace Sharplight.Architectures;

/// <summary>
/// Builds the decoder of a CogVideoX VAE (<c>AutoencoderKLCogVideoX</c>) as the streamed pair <see cref="VideoDiffusionGraphs.VaeDecodeFirst"/>
/// / <see cref="VideoDiffusionGraphs.VaeDecodeNext"/> over chunks of latent frames, as diffusers decodes it: the first chunk holds
/// 2 + T mod 2 latent frames (T when T &lt; 2), every further chunk 2 (<see cref="VideoConfigKeys.DecodeChunkFrames"/>). Activations are
/// frames-as-batch [n, C, H, W]; a causal 3-D convolution is one 2-D convolution over the frame windows stacked along the channels (zero
/// spatial padding), its two frames before the chunk the first frame repeated (first chunk) or the cache of the previous chunk. Every
/// norm is a spatial norm: a group norm whose statistics span the chunk's frames, scaled and shifted per pixel by 1×1×1 convolutions of
/// the chunk's latents (computed at latent resolution and upsampled by nearest neighbours, as the convolutions commute with it).
/// Upsamplers double the size (and, in the first two levels, the frames: all of an even chunk, all but the first of an odd one) before a
/// 3×3 convolution. The output frames are clamped and scaled to [0, 1]. For image-to-video it also builds the encoder of one image
/// (<see cref="VideoDiffusionGraphs.VaeEncode"/>): on a single frame every causal convolution sees that frame in all its time taps, so the
/// encoder is a 2-D network over the summed kernels (plain group norms, bottom / right padded stride-2 downsampling, the time
/// compression a no-op on one frame), returning the posterior mean in model space.
/// </summary>
/// <remarks>
/// Canonical weights (diffusers names under <c>vae.</c>): causal convolutions <c>decoder.{name}.conv.weight</c> [O, kt·C, kh, kw] (time
/// taps folded into the input channels) and bias; spatial norms <c>{name}.norm_layer.weight|bias</c>, <c>{name}.conv_y.conv.*</c>,
/// <c>{name}.conv_b.conv.*</c>; 1×1×1 shortcuts <c>conv_shortcut.weight</c>; upsamplers <c>upsamplers.0.conv.*</c> (2-D). Encoder:
/// <c>encoder.{name}.conv.weight</c> [O, C, kh, kw] (the time taps summed), group norms <c>norm1|norm2|norm_out</c>,
/// <c>down_blocks.{i}.downsamplers.0.conv</c>, shortcuts <c>conv_shortcut.weight</c> [O, C, 1, 1].
/// </remarks>
internal sealed class CogVideoXVaeGraphBuilder
{
    private const string P = "vae.decoder.";
    private const float Eps = 1e-6f;

    /// <summary>The stacked convolution input of one frame group stays below this many bytes.</summary>
    private const long ChunkBytes = 1L << 30;

    private readonly GraphBuilder _b;
    private readonly int _groups;
    private readonly bool _first;
    private readonly bool _clamp;
    private Value _latents = null!;

    private CogVideoXVaeGraphBuilder(Func<string, WeightInfo?> weights, int groups, bool first, bool clamp = true, string? graph = null)
    {
        _clamp = clamp;
        _b = new GraphBuilder(graph ?? (first ? VideoDiffusionGraphs.VaeDecodeFirst : VideoDiffusionGraphs.VaeDecodeNext), weights);
        _groups = groups;
        _first = first;
    }

    /// <summary>Builds the encoder graph of one image ([3, H, W] in [0, 1] → the first latent frame [C, h, w] in model space).</summary>
    /// <param name="weights">Canonical weight lookup.</param>
    /// <param name="latentChannels">Latent channels.</param>
    /// <param name="scalingFactor">The latent scaling factor.</param>
    /// <param name="invertScale">Divide the mean by the scaling factor instead of multiplying (CogVideoX 1.5's start images).</param>
    /// <param name="groups">Group-norm groups.</param>
    /// <param name="height">Image height.</param>
    /// <param name="width">Image width.</param>
    public static ComputeGraph BuildEncoder(Func<string, WeightInfo?> weights, int latentChannels, float scalingFactor, bool invertScale, int groups,
        long height, long width)
        => new CogVideoXVaeGraphBuilder(weights, groups, first: true, graph: VideoDiffusionGraphs.VaeEncode).Encoder(latentChannels, invertScale ? 1f / scalingFactor : scalingFactor, height, width);

    private ComputeGraph Encoder(int channels, float scale, long height, long width)
    {
        const string e = "vae.encoder.";
        var image = _b.Input(VideoDiffusionGraphs.Image, InputRole.Other, DataType.F32, new Shape(3, height, width));
        var x = DiffusionBlocks.Conv(_b, _b.Reshape(_b.Scale(image, 2f, -1f), 1, 3, height, width), e + "conv_in.conv");
        for (int i = 0; _b.HasWeight($"{e}down_blocks.{i}.resnets.0.conv1.conv.weight"); i++)
        {
            using var _ = _b.Group($"down.{i}");
            for (int r = 0; _b.HasWeight($"{e}down_blocks.{i}.resnets.{r}.conv1.conv.weight"); r++)
            {
                x = EncoderResidualBlock(x, $"{e}down_blocks.{i}.resnets.{r}");
            }

            if (_b.HasWeight($"{e}down_blocks.{i}.downsamplers.0.conv.weight"))
            {
                x = DiffusionBlocks.Conv(_b, x, $"{e}down_blocks.{i}.downsamplers.0.conv", stride: 2, pads: [0, 0, 1, 1]);
            }
        }

        using (_b.Group("mid"))
        {
            for (int r = 0; _b.HasWeight($"{e}mid_block.resnets.{r}.conv1.conv.weight"); r++)
            {
                x = EncoderResidualBlock(x, $"{e}mid_block.resnets.{r}");
            }
        }

        x = DiffusionBlocks.Conv(_b, _b.Silu(DiffusionBlocks.GroupNorm(_b, x, e + "norm_out", _groups, Eps)), e + "conv_out.conv");
        long h = x.Shape[2].Fixed;
        long w = x.Shape[3].Fixed;
        var mean = _b.Slice(x, 1, 0, channels);
        _b.Output(VideoDiffusionGraphs.Latent, _b.Reshape(_b.Scale(_b.Contiguous(mean), scale), channels, h, w));
        return _b.Build();
    }

    private Value EncoderResidualBlock(Value x, string prefix)
    {
        var h = DiffusionBlocks.Conv(_b, _b.Silu(DiffusionBlocks.GroupNorm(_b, x, prefix + ".norm1", _groups, Eps)), prefix + ".conv1.conv");
        h = DiffusionBlocks.Conv(_b, _b.Silu(DiffusionBlocks.GroupNorm(_b, h, prefix + ".norm2", _groups, Eps)), prefix + ".conv2.conv");
        Value shortcut = x;
        if (_b.HasWeight(prefix + ".conv_shortcut.conv.weight"))
        {
            shortcut = DiffusionBlocks.Conv(_b, x, prefix + ".conv_shortcut.conv");
        }
        else if (_b.HasWeight(prefix + ".conv_shortcut.weight"))
        {
            shortcut = DiffusionBlocks.Conv(_b, x, prefix + ".conv_shortcut");
        }

        return _b.Add(h, shortcut);
    }

    /// <summary>Latent frames per decoded chunk after the first.</summary>
    public const int ChunkFrames = 2;

    /// <summary>Latent frames of the first decoded chunk of a video of <paramref name="latentFrames"/> latent frames (diffusers' batching).</summary>
    /// <param name="latentFrames">Latent frames of the video.</param>
    public static int FirstChunkFrames(long latentFrames)
    {
        long batches = Math.Max(latentFrames / ChunkFrames, 1);
        return (int)(latentFrames - ChunkFrames * (batches - 1));
    }

    /// <summary>Builds the decoder graph of one chunk.</summary>
    /// <param name="weights">Canonical weight lookup.</param>
    /// <param name="latentChannels">Latent channels.</param>
    /// <param name="scalingFactor">The latent scaling factor (latents are divided by it).</param>
    /// <param name="groups">Group-norm groups.</param>
    /// <param name="temporalCompression">Temporal compression (4: the first log2 levels double the frames).</param>
    /// <param name="chunkFrames">Latent frames of the chunk.</param>
    /// <param name="latentHeight">Latent height.</param>
    /// <param name="latentWidth">Latent width.</param>
    /// <param name="first">The first chunk (no cache inputs) or a further one.</param>
    /// <param name="clamp">Clamp the frames to [0, 1]; spatial decode tiles are blended unclamped (as diffusers' tiled decode does) and clamped
    /// after.</param>
    public static ComputeGraph BuildDecoder(Func<string, WeightInfo?> weights, int latentChannels, float scalingFactor, int groups, int temporalCompression,
        long chunkFrames, long latentHeight, long latentWidth, bool first, bool clamp = true)
        => new CogVideoXVaeGraphBuilder(weights, groups, first, clamp).Decoder(latentChannels, scalingFactor, temporalCompression, chunkFrames, latentHeight, latentWidth);

    private ComputeGraph Decoder(int channels, float scalingFactor, int temporalCompression, long frames, long height, long width)
    {
        var latent = _b.Input(VideoDiffusionGraphs.Latent, InputRole.Other, DataType.F32, new Shape(channels, frames, height, width));
        _latents = _b.Scale(_b.Contiguous(_b.Permute(latent, 1, 0, 2, 3)), 1f / scalingFactor);
        var x = CausalConv(_latents, P + "conv_in");
        using (_b.Group("mid"))
        {
            for (int r = 0; _b.HasWeight($"{P}mid_block.resnets.{r}.conv1.conv.weight"); r++)
            {
                x = ResidualBlock(x, $"{P}mid_block.resnets.{r}");
            }
        }

        int temporalLevels = (int)Math.Log2(temporalCompression);
        for (int i = 0; _b.HasWeight($"{P}up_blocks.{i}.resnets.0.conv1.conv.weight"); i++)
        {
            using var _ = _b.Group($"up.{i}");
            string p = $"{P}up_blocks.{i}";
            for (int r = 0; _b.HasWeight($"{p}.resnets.{r}.conv1.conv.weight"); r++)
            {
                x = ResidualBlock(x, $"{p}.resnets.{r}");
            }

            if (_b.HasWeight($"{p}.upsamplers.0.conv.weight"))
            {
                x = Upsample(x, $"{p}.upsamplers.0.conv", compressTime: i < temporalLevels);
            }
        }

        x = CausalConv(_b.Silu(SpatialNorm(x, P + "norm_out")), P + "conv_out");
        var clamped = _clamp ? _b.Emit1("Clip", [x], Attributes.From(("min", -1f), ("max", 1f))) : x;
        _b.Output(VideoDiffusionGraphs.Frames, _b.Scale(clamped, 0.5f, 0.5f));
        return _b.Build();
    }

    private Value ResidualBlock(Value x, string prefix)
    {
        var h = CausalConv(_b.Silu(SpatialNorm(x, prefix + ".norm1")), prefix + ".conv1");
        h = CausalConv(_b.Silu(SpatialNorm(h, prefix + ".norm2")), prefix + ".conv2");
        Value shortcut = x;
        if (_b.HasWeight(prefix + ".conv_shortcut.conv.weight"))
        {
            shortcut = CausalConv(x, prefix + ".conv_shortcut");
        }
        else if (_b.HasWeight(prefix + ".conv_shortcut.weight"))
        {
            shortcut = Conv2d(x, prefix + ".conv_shortcut", 0);
        }

        return _b.Add(h, shortcut);
    }

    /// <summary>
    /// <c>CogVideoXSpatialNorm3D</c>: group norm of f over the chunk's frames, times conv_y(z) plus conv_b(z), with the chunk's latents z
    /// resized (nearest) to f's frames and size; an odd chunk of several frames maps its first latent frame to f's first frame and the
    /// others evenly to the rest.
    /// </summary>
    private Value SpatialNorm(Value f, string prefix)
    {
        long frames = f.Shape[0].Fixed;
        long height = f.Shape[2].Fixed;
        long width = f.Shape[3].Fixed;
        var normed = GroupNorm(f, prefix + ".norm_layer");
        // The scale and shift maps depend on the latents alone: scheduled after f, or every norm's full-size maps would be computed up
        // front and held until use (about 10 GB per decoded 720×480 frame).
        var latents = _b.After(_latents, normed);
        var y = Expand(Conv2d(latents, prefix + ".conv_y.conv", 0), frames, height, width);
        var b = Expand(Conv2d(latents, prefix + ".conv_b.conv", 0), frames, height, width);
        return _b.Add(_b.Mul(normed, y), b);
    }

    /// <summary>Nearest resize of latent-frame maps [n, C, h, w] to [frames, C, height, width] (diffusers' <c>F.interpolate</c> of z).</summary>
    private Value Expand(Value z, long frames, long height, long width)
    {
        long n = z.Shape[0].Fixed;
        if (z.Shape[2].Fixed != height || z.Shape[3].Fixed != width)
        {
            z = _b.Emit1("Resize", [z], Attributes.From(("size", new[] { height, width }), ("mode", "nearest"), ("coord", "asymmetric"), ("nearest_mode", "floor")));
        }

        if (n == frames)
        {
            return z;
        }

        if (frames > 1 && frames % 2 == 1 && n > 1)
        {
            // First frame alone, the rest repeated evenly.
            var rest = RepeatFrames(_b.Slice(z, 0, 1, n - 1), (frames - 1) / (n - 1));
            return _b.Concat(0, _b.Slice(z, 0, 0, 1), rest);
        }

        return RepeatFrames(z, frames / n);
    }

    /// <summary>Repeats every frame of [n, C, H, W] <paramref name="times"/> times in place (nearest temporal upsampling).</summary>
    private Value RepeatFrames(Value x, long times)
    {
        if (times == 1)
        {
            return x;
        }

        long n = x.Shape[0].Fixed;
        long channels = x.Shape[1].Fixed;
        long height = x.Shape[2].Fixed;
        long width = x.Shape[3].Fixed;
        var flat = _b.Reshape(x, n, 1, channels * height * width);
        var repeated = _b.Emit1("Expand", [flat], Attributes.From(("shape", new[] { n, times, channels * height * width })));
        return _b.Reshape(_b.Contiguous(repeated), n * times, channels, height, width);
    }

    /// <summary>
    /// <c>CogVideoXUpsample3D</c>: nearest ×2 spatially and, with <paramref name="compressTime"/>, ×2 in time (every frame of an even chunk,
    /// all but the first of an odd chunk of several frames), then the 3×3 convolution per frame.
    /// </summary>
    private Value Upsample(Value x, string prefix, bool compressTime)
    {
        long frames = x.Shape[0].Fixed;
        long[] size = [x.Shape[2].Fixed * 2, x.Shape[3].Fixed * 2];
        x = _b.Emit1("Resize", [x], Attributes.From(("size", size), ("mode", "nearest"), ("coord", "asymmetric"), ("nearest_mode", "floor")));
        if (compressTime && frames > 1)
        {
            x = frames % 2 == 1
                ? _b.Concat(0, _b.Slice(x, 0, 0, 1), RepeatFrames(_b.Slice(x, 0, 1, frames - 1), 2))
                : RepeatFrames(x, 2);
        }

        return Conv2d(x, prefix, 1);
    }

    /// <summary>A per-frame 2-D convolution with zero padding.</summary>
    private Value Conv2d(Value x, string prefix, long pad)
    {
        var weight = _b.Weight(prefix + ".weight");
        var bias = _b.TryWeight(prefix + ".bias");
        var attributes = Attributes.From(("strides", new[] { 1L, 1L }), ("pads", new[] { pad, pad, pad, pad }));
        return _b.Emit1("Conv", bias is null ? [x, weight] : [x, weight, bias], attributes);
    }

    /// <summary>
    /// <c>CogVideoXCausalConv3d</c> (pad mode "first"): the kt − 1 frames before the chunk are its first frame repeated (first chunk) or the
    /// cache input of the previous chunk; the last kt − 1 frames of that padded input are the cache output. The windows of kt frames are
    /// stacked along the channels (time-tap-major) for the folded 2-D kernel with zero spatial padding, in groups of frames so the stacked
    /// windows of one group exist at a time.
    /// </summary>
    private Value CausalConv(Value x, string module)
    {
        string prefix = module + ".conv";
        var weight = _b.Weight(prefix + ".weight");
        var bias = _b.TryWeight(prefix + ".bias");
        long frames = x.Shape[0].Fixed;
        long channels = x.Shape[1].Fixed;
        long taps = weight.Shape[1].Fixed / channels;
        long half = weight.Shape[2].Fixed / 2;
        if (taps == 1)
        {
            return Conv2d(x, prefix, half);
        }

        string cacheName = module["vae.".Length..];
        Value padded;
        if (_first)
        {
            var first = _b.Slice(x, 0, 0, 1);
            padded = _b.Concat(0, [.. Enumerable.Repeat(first, (int)(taps - 1)), x]);
        }
        else
        {
            var cache = _b.Input(VideoDiffusionGraphs.CacheInPrefix + cacheName, InputRole.Other, DataType.F32,
                new Shape(taps - 1, channels, x.Shape[2].Fixed, x.Shape[3].Fixed));
            padded = _b.Concat(0, cache, x);
        }

        _b.Output(VideoDiffusionGraphs.CacheOutPrefix + cacheName, _b.Contiguous(_b.Slice(padded, 0, frames, taps - 1)));
        long frameBytes = taps * channels * (x.Shape[2].Fixed + 2 * half) * (x.Shape[3].Fixed + 2 * half) * sizeof(float);
        long group = Math.Clamp(ChunkBytes / Math.Max(1, frameBytes), 1, frames);
        var outputs = new List<Value>();
        var attributes = Attributes.From(("strides", new[] { 1L, 1L }), ("pads", new[] { half, half, half, half }));
        for (long start = 0; start < frames; start += group)
        {
            long count = Math.Min(group, frames - start);
            var windows = new Value[taps];
            for (int j = 0; j < taps; j++)
            {
                windows[j] = _b.Slice(padded, 0, start + j, count);
            }

            var input = _b.Concat(1, windows);
            if (outputs.Count > 0)
            {
                input = _b.After(input, outputs[^1]);
            }

            outputs.Add(_b.Emit1("Conv", bias is null ? [input, weight] : [input, weight, bias], attributes));
        }

        while (outputs.Count > 1)
        {
            outputs = [.. outputs.Chunk(64).Select(chunk => chunk.Length == 1 ? chunk[0] : _b.Concat(0, chunk))];
        }

        return outputs[0];
    }

    /// <summary>Group normalization of frames [T, C, H, W] with statistics over the group's channels in all frames of the chunk.</summary>
    private Value GroupNorm(Value x, string prefix)
    {
        long frames = x.Shape[0].Fixed;
        long channels = x.Shape[1].Fixed;
        long height = x.Shape[2].Fixed;
        long width = x.Shape[3].Fixed;
        if (frames == 1)
        {
            return DiffusionBlocks.GroupNorm(_b, x, prefix, _groups, Eps);
        }

        var volume = _b.Reshape(_b.Contiguous(_b.Permute(_b.Reshape(x, frames, channels, height * width), 1, 0, 2)), 1, channels, frames, height * width);
        var normed = DiffusionBlocks.GroupNorm(_b, volume, prefix, _groups, Eps);
        return _b.Reshape(_b.Contiguous(_b.Permute(_b.Reshape(normed, channels, frames, height * width), 1, 0, 2)), frames, channels, height, width);
    }
}
