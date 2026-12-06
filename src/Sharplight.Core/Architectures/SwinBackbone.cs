using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// A Swin transformer (v1) backbone as Hugging Face's <c>SwinBackbone</c> runs it: a 4 x 4 patch convolution with a norm, four stages of window-attention blocks
/// (zero padding to whole windows after the block's first norm, cyclic shift by half a window on odd blocks, relative position bias) separated by patch merging,
/// and a norm on every stage's output. Every stage is partitioned and shifted, also when its grid is not larger than the window (the backbone passes
/// <c>always_partition</c>, so <c>set_shift_and_window_size</c> does not clamp them as in a plain Swin model).
/// </summary>
/// <remarks>
/// Weights under the prefix: <c>patch_embed.{weight,bias}</c> (convolution [C, 3, 4, 4]), <c>patch_norm</c>, per block <c>layers.{s}.blocks.{j}.{norm1, attn.q, attn.k,
/// attn.v, attn.o, attn.relative_position_bias_table, norm2, mlp.up, mlp.down}</c>, per merge <c>layers.{s}.merge.{norm, reduction}</c> (reduction without bias), and
/// the output norms <c>norms.{s}</c>. BiRefNet's encoder (<see cref="BiRefNetAdapter"/>) is the same network under the authors' fused-qkv names.
/// </remarks>
internal sealed class SwinBackbone(GraphBuilder b, ConstantCache constants, string prefix, int embed, int[] depths, int[] heads, int window, float eps)
{
    /// <summary>
    /// The four stage outputs [1, C·2^s, h_s, w_s] of the image <paramref name="pixels"/> [1, 3, H, W]: h_0 = ⌈H / 4⌉, h_(s+1) = ⌈h_s / 2⌉ (likewise w). Sizes
    /// that are not multiples of 32 are zero-padded as transformers' <c>maybe_pad</c> does: the pixels at the bottom / right to a multiple of 4 before the patch
    /// convolution (after normalization), an odd grid by one row / column before every patch merging (#1863).
    /// </summary>
    public Value[] Build(Value pixels, int height, int width)
    {
        var maps = new Value[depths.Length];
        int h = (height + 3) / 4;
        int w = (width + 3) / 4;
        int c = embed;
        if (h * 4 != height || w * 4 != width)
        {
            pixels = b.Emit1("Pad", [pixels], Attributes.From(("pads", new long[] { 0, 0, 0, 0, 0, 0, (h * 4) - height, (w * 4) - width }), ("mode", "constant"), ("value", 0f)));
        }

        var embedded = b.Emit1("Conv", [pixels, b.Weight(prefix + "patch_embed.weight"), b.Weight(prefix + "patch_embed.bias")],
            Attributes.From(("strides", new long[] { 4, 4 }), ("pads", new long[] { 0, 0, 0, 0 })));
        var x = LayerNorm(Rows(embedded, c, h, w), prefix + "patch_norm");
        for (int s = 0; s < depths.Length; s++)
        {
            using var stage = b.Group($"{prefix}layers.{s}");
            for (int j = 0; j < depths[s]; j++)
            {
                x = Block(x, $"{prefix}layers.{s}.blocks.{j}.", c, heads[s], h, w, window, j % 2 == 1 ? window / 2 : 0);
            }

            maps[s] = Map(LayerNorm(x, $"{prefix}norms.{s}"), c, h, w);
            if (s < depths.Length - 1)
            {
                x = Merge(x, $"{prefix}layers.{s}.merge.", h, w, c);
                h = (h + 1) / 2;
                w = (w + 1) / 2;
                c *= 2;
            }
        }

        return maps;
    }

    // One block over rows x [H·W, C]: pre-norm window attention over zero-padded windows (shifted when shift > 0) and a pre-norm MLP.
    private Value Block(Value x, string p, int c, int headCount, int height, int width, int window, int shift)
    {
        int d = c / headCount;
        int n = window * window;
        int hp = SwinWindows.Padded(height, window);
        int wp = SwinWindows.Padded(width, window);
        int windows = hp / window * (wp / window);
        long batch = (long)windows * headCount;

        var h = LayerNorm(x, p + "norm1");
        var (into, back) = SwinWindows.Indices(height, width, window, shift);
        if (hp != height || wp != width)
        {
            h = b.Concat(0, h, constants.F32($"swin_zero_row_{c}", new Shape(1, c), () => new float[c]));
        }

        h = b.Gather(h, constants.I32($"swin_win_{height}_{width}_{window}_{shift}", () => into));
        Value Heads(string name) => b.Reshape(b.Permute(b.Reshape(b.Linear(h, p + name + ".weight", p + name + ".bias"), windows, n, headCount, d), 0, 2, 1, 3), batch, n, d);
        var scores = b.Emit1("BatchMatMul", [Heads("attn.q"), Heads("attn.k")], Attributes.From(("trans_b", true), ("alpha", 1f / MathF.Sqrt(d))));
        scores = b.Reshape(scores, windows, headCount, n, n);
        var table = b.Gather(b.Weight(p + "attn.relative_position_bias_table"), constants.I32($"swin_rel_index_{window}", () => SwinWindows.RelativeIndex(window)));
        scores = b.Add(scores, b.Permute(b.Reshape(table, n, n, headCount), 2, 0, 1));
        if (shift > 0)
        {
            scores = b.Add(scores, constants.F32($"swin_mask_{hp}_{wp}_{window}_{shift}", new Shape(windows, 1, n, n), () => SwinWindows.ShiftMask(hp, wp, window, shift)));
        }

        var probs = b.Emit1("Softmax", [b.Reshape(scores, batch, n, n)]);
        var o = b.Emit1("BatchMatMul", [probs, Heads("attn.v")]);
        o = b.Reshape(b.Contiguous(b.Permute(b.Reshape(o, windows, headCount, n, d), 0, 2, 1, 3)), (long)windows * n, c);
        o = b.Linear(o, p + "attn.o.weight", p + "attn.o.bias");
        o = b.Gather(o, constants.I32($"swin_unwin_{height}_{width}_{window}_{shift}", () => back));
        x = b.Add(x, o);
        var m = b.Linear(b.Unary("Gelu", b.Linear(LayerNorm(x, p + "norm2"), p + "mlp.up.weight", p + "mlp.up.bias")), p + "mlp.down.weight", p + "mlp.down.bias");
        return b.Add(x, m);
    }

    // Patch merging: the cells (0, 0), (1, 0), (0, 1), (1, 1) of every 2 x 2 neighbourhood side by side, normalized and reduced to twice the channels; an odd
    // grid gets a zero row / column at the bottom / right first.
    private Value Merge(Value x, string p, int height, int width, int c)
    {
        long hh = (height + 1) / 2;
        long hw = (width + 1) / 2;
        if (height % 2 != 0 || width % 2 != 0)
        {
            x = b.Emit1("Pad", [b.Reshape(x, height, width, c)], Attributes.From(("pads", new long[] { 0, 0, 0, height % 2, width % 2, 0 }), ("mode", "constant"), ("value", 0f)));
        }

        var grid = b.Reshape(x, hh, 2, hw, 2, c);
        var parts = new Value[4];
        for (int col = 0; col < 2; col++)
        {
            for (int row = 0; row < 2; row++)
            {
                parts[(col * 2) + row] = b.Reshape(b.Slice(b.Slice(grid, 1, row, 1), 3, col, 1), hh * hw, c);
            }
        }

        return b.Linear(LayerNorm(b.Concat(1, parts), p + "norm"), p + "reduction.weight");
    }

    private Value LayerNorm(Value x, string name)
        => b.Emit1("LayerNorm", [x, b.Weight(name + ".weight"), b.Weight(name + ".bias")], Attributes.From(("eps", eps)));

    private Value Rows(Value map, int channels, int height, int width)
        => b.Reshape(b.Contiguous(b.Permute(map, 0, 2, 3, 1)), (long)height * width, channels);

    private Value Map(Value rows, int channels, int height, int width)
        => b.Contiguous(b.Permute(b.Reshape(rows, 1, height, width, channels), 0, 3, 1, 2));
}
