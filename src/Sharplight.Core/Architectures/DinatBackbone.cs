using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// A DiNAT (dilated neighborhood attention transformer, #971) as Hugging Face's <c>DinatModel</c> / <c>DinatBackbone</c> runs it: an overlapping patch embedding
/// (two 3 x 3 stride-2 convolutions without an activation between them) with a norm, stages of pre-norm neighborhood-attention blocks (each query attends to its
/// kernel × kernel neighbourhood on a grid dilated by the block's dilation, windows shifted inwards at the borders as in NATTEN, relative position bias
/// [heads, 2k - 1, 2k - 1]; a grid smaller than kernel × dilation is zero padded at the bottom and right for the attention, as transformers' <c>maybe_pad</c>)
/// separated by 3 x 3 stride-2 convolution downsamplers with a norm.
/// </summary>
/// <remarks>
/// The attention gathers every query's kernel² keys and values (<see cref="NeighborhoodWindows"/>), in chunks of queries that keep the gathered rows below
/// <see cref="ChunkBytes"/>, and runs them as batched matrix products of one query row each.
/// Weights under the prefix: <c>patch_embed.{0,1}.{weight,bias}</c>, <c>patch_norm</c>, per block <c>layers.{s}.blocks.{j}.{norm1, attn.q, attn.k, attn.v,
/// attn.rpb, attn.o, norm2, mlp.up, mlp.down}</c>, per downsampler <c>layers.{s}.down.{conv.weight, norm}</c> and, for <see cref="FeatureMaps"/>, the output
/// norms <c>norms.{s}</c>.
/// </remarks>
internal sealed class DinatBackbone(GraphBuilder b, ConstantCache constants, string prefix, int embed, int[] depths, int[] heads, int kernel, int[][] dilations, float eps)
{
    /// <summary>The size above which a layer's gathered keys (or values) are split into several chunks of queries.</summary>
    public const long ChunkBytes = 128L << 20;

    /// <summary>The four stage outputs [1, C·2^s, H/(4·2^s), W/(4·2^s)] of <c>DinatBackbone</c>, each normalized by <c>norms.{s}</c> (H and W multiples of 32).</summary>
    public Value[] FeatureMaps(Value pixels)
    {
        var stages = Build(pixels);
        var maps = new Value[stages.Length];
        for (int s = 0; s < stages.Length; s++)
        {
            var (rows, h, w) = stages[s];
            int c = embed << s;
            maps[s] = b.Contiguous(b.Permute(b.Reshape(LayerNorm(rows, $"{prefix}norms.{s}", 1e-5f), 1, h, w, c), 0, 3, 1, 2));
        }

        return maps;
    }

    /// <summary>Every stage's output before its downsampler as rows [h·w, C·2^s] with its grid size.</summary>
    public (Value Rows, int Height, int Width)[] Build(Value pixels)
    {
        var stages = new (Value, int, int)[depths.Length];
        var half = Conv(pixels, prefix + "patch_embed.0.weight", prefix + "patch_embed.0.bias");
        var embedded = Conv(half, prefix + "patch_embed.1.weight", prefix + "patch_embed.1.bias");
        int h = (int)embedded.Shape[2].Fixed;
        int w = (int)embedded.Shape[3].Fixed;
        int c = embed;
        var x = LayerNorm(Rows(embedded, c, h, w), prefix + "patch_norm", 1e-5f);
        for (int s = 0; s < depths.Length; s++)
        {
            using var stage = b.Group($"{prefix}layers.{s}");
            for (int j = 0; j < depths[s]; j++)
            {
                x = Block(x, $"{prefix}layers.{s}.blocks.{j}.", c, heads[s], h, w, dilations[s][j]);
            }

            stages[s] = (x, h, w);
            if (s < depths.Length - 1)
            {
                var down = b.Emit1("Conv", [Map(x, c, h, w), b.Weight($"{prefix}layers.{s}.down.conv.weight")],
                    Attributes.From(("strides", new long[] { 2, 2 }), ("pads", new long[] { 1, 1, 1, 1 })));
                h = (int)down.Shape[2].Fixed;
                w = (int)down.Shape[3].Fixed;
                c *= 2;
                x = LayerNorm(Rows(down, c, h, w), $"{prefix}layers.{s}.down.norm", 1e-5f);
            }
        }

        return stages;
    }

    // One block over rows x [H·W, C]: pre-norm neighborhood attention (on the grid zero-padded to kernel × dilation if it is smaller) and a pre-norm MLP.
    private Value Block(Value x, string p, int c, int headCount, int height, int width, int dilation)
    {
        int window = kernel * dilation;
        int hp = Math.Max(height, window);
        int wp = Math.Max(width, window);
        var h = LayerNorm(x, p + "norm1", eps);
        if (hp != height || wp != width)
        {
            h = b.Concat(0, h, constants.F32($"dinat_zero_row_{c}", new Shape(1, c), () => new float[c]));
            h = b.Gather(h, constants.I32($"dinat_pad_{height}_{width}_{hp}_{wp}", () => PadIndex(height, width, hp, wp)));
        }

        var o = Attention(h, p + "attn.", c, headCount, hp, wp, dilation);
        if (hp != height || wp != width)
        {
            o = b.Gather(o, constants.I32($"dinat_crop_{height}_{width}_{hp}_{wp}", () => CropIndex(height, width, wp)));
        }

        x = b.Add(x, b.Linear(o, p + "attn.o.weight", p + "attn.o.bias"));
        var m = b.Linear(b.Unary("Gelu", b.Linear(LayerNorm(x, p + "norm2", eps), p + "mlp.up.weight", p + "mlp.up.bias")), p + "mlp.down.weight", p + "mlp.down.bias");
        return b.Add(x, m);
    }

    // Neighborhood attention of the rows h [H·W, C] (the grid the windows are taken on) before the output projection.
    private Value Attention(Value h, string p, int c, int headCount, int height, int width, int dilation)
    {
        int d = c / headCount;
        int kk = kernel * kernel;
        int side = (2 * kernel) - 1;
        int n = height * width;
        var q = b.Linear(h, p + "q.weight", p + "q.bias");
        var k = b.Linear(h, p + "k.weight", p + "k.bias");
        var v = b.Linear(h, p + "v.weight", p + "v.bias");

        // The bias table as rows [(2k - 1)², heads], so a gather of table entries yields every head's bias at once.
        var table = b.Contiguous(b.Permute(b.Reshape(b.Weight(p + "rpb"), headCount, (long)side * side), 1, 0));
        int chunk = (int)Math.Clamp(ChunkBytes / ((long)kk * c * sizeof(float)), 1, n);
        var parts = new List<Value>();
        for (int first = 0; first < n; first += chunk)
        {
            int count = Math.Min(chunk, n - first);
            string tag = $"{height}_{width}_{kernel}_{dilation}_{first}_{count}";
            int start = first;
            var keys = constants.I32($"dinat_keys_{tag}", () => NeighborhoodWindows.Keys(height, width, kernel, dilation, start, count));
            var biases = constants.I32($"dinat_bias_{tag}", () => NeighborhoodWindows.Biases(height, width, kernel, dilation, start, count));
            Value Window(Value rows) => b.Reshape(b.Permute(b.Reshape(b.Gather(rows, keys), count, kk, headCount, d), 0, 2, 1, 3), (long)count * headCount, kk, d);
            var qc = b.Reshape(count == n ? q : b.Slice(q, 0, first, count), (long)count * headCount, 1, d);
            var scores = b.Emit1("BatchMatMul", [qc, Window(k)], Attributes.From(("trans_b", true), ("alpha", 1f / MathF.Sqrt(d))));
            var bias = b.Permute(b.Reshape(b.Gather(table, biases), count, kk, headCount), 0, 2, 1);
            scores = b.Add(b.Reshape(scores, count, headCount, kk), bias);
            var probs = b.Emit1("Softmax", [b.Reshape(scores, (long)count * headCount, 1, kk)]);
            parts.Add(b.Reshape(b.Emit1("BatchMatMul", [probs, Window(v)]), count, c));
        }

        return parts.Count == 1 ? parts[0] : b.Concat(0, [.. parts]);
    }

    // The source row of every position of the height_p × width_p grid (height · width: the zero row).
    private static int[] PadIndex(int height, int width, int hp, int wp)
    {
        var index = new int[hp * wp];
        for (int i = 0; i < hp; i++)
        {
            for (int j = 0; j < wp; j++)
            {
                index[(i * wp) + j] = i < height && j < width ? (i * width) + j : height * width;
            }
        }

        return index;
    }

    // The padded row of every position of the height × width grid.
    private static int[] CropIndex(int height, int width, int wp)
    {
        var index = new int[height * width];
        for (int i = 0; i < height; i++)
        {
            for (int j = 0; j < width; j++)
            {
                index[(i * width) + j] = (i * wp) + j;
            }
        }

        return index;
    }

    private Value Conv(Value x, string weight, string bias)
        => b.Emit1("Conv", [x, b.Weight(weight), b.Weight(bias)], Attributes.From(("strides", new long[] { 2, 2 }), ("pads", new long[] { 1, 1, 1, 1 })));

    private Value LayerNorm(Value x, string name, float epsilon)
        => b.Emit1("LayerNorm", [x, b.Weight(name + ".weight"), b.Weight(name + ".bias")], Attributes.From(("eps", epsilon)));

    private Value Rows(Value map, int channels, int height, int width)
        => b.Reshape(b.Contiguous(b.Permute(map, 0, 2, 3, 1)), (long)height * width, channels);

    private Value Map(Value rows, int channels, int height, int width)
        => b.Contiguous(b.Permute(b.Reshape(rows, 1, height, width, channels), 0, 3, 1, 2));
}
