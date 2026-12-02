using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// A Swin transformer v2 backbone as Hugging Face's <c>Swinv2Backbone</c> runs it (MiDaS 3.1 / DPT on Swin-v2): a 4 x 4 patch convolution with a norm and four
/// stages of window-attention blocks separated by patch merging. Differences from v1 (<see cref="SwinBackbone"/>): scaled cosine attention (L2-normalized
/// queries and keys times a learned per-head scale exp(min(τ, ln 100))), a continuous position bias (an MLP over log-spaced relative coordinates,
/// 16 · sigmoid of its output) instead of a bias table, post-norm residuals (x + norm(attention(x)), x + norm(mlp(x))), patch merging reduces before its norm,
/// and the stage outputs carry no extra norm. Windows are clamped as in a plain Swin model: a stage whose grid is not larger than the window uses the grid as
/// its window and does not shift.
/// </summary>
/// <remarks>
/// Weights under the prefix: <c>patch_embed.{weight,bias}</c> (convolution [C, 3, 4, 4]), <c>patch_norm</c>, per block <c>layers.{s}.blocks.{j}.{attn.q, attn.k
/// (no bias), attn.v, attn.o, attn.logit_scale ([heads, 1, 1]), attn.cpb.fc1 ([512, 2] + bias), attn.cpb.fc2 ([heads, 512], no bias), norm1, norm2, mlp.up,
/// mlp.down}</c>, per merge <c>layers.{s}.merge.{reduction (no bias), norm}</c>. <paramref name="pretrainedWindows"/>: transformers' <c>pretrained_window_sizes</c>
/// per stage (0 = the stage's own window), the divisor of the relative coordinates.
/// </remarks>
internal sealed class Swinv2Backbone(GraphBuilder b, ConstantCache constants, string prefix, int embed, int[] depths, int[] heads, int window, int[] pretrainedWindows, float eps)
{
    /// <summary>The stage outputs [1, C·2^s, H/(4·2^s), W/(4·2^s)] of the image <paramref name="pixels"/> [1, 3, H, W] (H and W multiples of 32), before patch merging.</summary>
    public Value[] Build(Value pixels, int height, int width)
    {
        var maps = new Value[depths.Length];
        int h = height / 4;
        int w = width / 4;
        int c = embed;
        var embedded = b.Emit1("Conv", [pixels, b.Weight(prefix + "patch_embed.weight"), b.Weight(prefix + "patch_embed.bias")],
            Attributes.From(("strides", new long[] { 4, 4 }), ("pads", new long[] { 0, 0, 0, 0 })));
        var x = LayerNorm(Rows(embedded, c, h, w), prefix + "patch_norm");
        for (int s = 0; s < depths.Length; s++)
        {
            using var stage = b.Group($"{prefix}layers.{s}");
            // Swinv2Layer._compute_window_shift: the window is clamped to the grid, and such a stage does not shift.
            int win = Math.Min(Math.Min(h, w), window);
            int pretrained = s < pretrainedWindows.Length ? pretrainedWindows[s] : 0;
            for (int j = 0; j < depths[s]; j++)
            {
                int shift = j % 2 == 1 && Math.Min(h, w) > win ? window / 2 : 0;
                x = Block(x, $"{prefix}layers.{s}.blocks.{j}.", c, heads[s], h, w, win, shift, pretrained);
            }

            maps[s] = Map(x, c, h, w);
            if (s < depths.Length - 1)
            {
                x = Merge(x, $"{prefix}layers.{s}.merge.", h, w, c);
                h /= 2;
                w /= 2;
                c *= 2;
            }
        }

        return maps;
    }

    // One block over rows x [H·W, C]: window attention over zero-padded windows of x itself (shifted when shift > 0), then the post-norm residuals.
    private Value Block(Value x, string p, int c, int headCount, int height, int width, int window, int shift, int pretrained)
    {
        int d = c / headCount;
        int n = window * window;
        int hp = SwinWindows.Padded(height, window);
        int wp = SwinWindows.Padded(width, window);
        int windows = hp / window * (wp / window);
        long batch = (long)windows * headCount;

        var h = x;
        var (into, back) = SwinWindows.Indices(height, width, window, shift);
        if (hp != height || wp != width)
        {
            h = b.Concat(0, h, constants.F32($"swin_zero_row_{c}", new Shape(1, c), () => new float[c]));
        }

        h = b.Gather(h, constants.I32($"swin_win_{height}_{width}_{window}_{shift}", () => into));
        Value Heads(string name, bool normalize)
        {
            var y = b.Reshape(b.Linear(h, p + name + ".weight", p + name + ".bias"), windows, n, headCount, d);
            if (normalize)
            {
                // F.normalize: x / max(|x|, 1e-12).
                y = b.L2Norm(y, 1e-24f);
            }

            return b.Reshape(b.Permute(y, 0, 2, 1, 3), batch, n, d);
        }

        var scores = b.Emit1("BatchMatMul", [Heads("attn.q", true), Heads("attn.k", true)], Attributes.From(("trans_b", true)));
        var scale = b.Unary("Exp", b.Emit1("Clip", [b.Weight(p + "attn.logit_scale")], Attributes.From(("min", float.NegativeInfinity), ("max", MathF.Log(100f)))));
        scores = b.Mul(b.Reshape(scores, windows, headCount, n, n), b.Reshape(scale, 1, headCount, 1, 1));
        scores = b.Add(scores, PositionBias(p, headCount, window, pretrained));
        if (shift > 0)
        {
            // transformers adds the shift mask twice (Swinv2SelfAttention.forward).
            var mask = constants.F32($"swin_mask_{hp}_{wp}_{window}_{shift}", new Shape(windows, 1, n, n), () => SwinWindows.ShiftMask(hp, wp, window, shift));
            scores = b.Add(scores, b.Scale(mask, 2f));
        }

        var probs = b.Emit1("Softmax", [b.Reshape(scores, batch, n, n)]);
        var o = b.Emit1("BatchMatMul", [probs, Heads("attn.v", false)]);
        o = b.Reshape(b.Contiguous(b.Permute(b.Reshape(o, windows, headCount, n, d), 0, 2, 1, 3)), (long)windows * n, c);
        o = b.Linear(o, p + "attn.o.weight", p + "attn.o.bias");
        o = b.Gather(o, constants.I32($"swin_unwin_{height}_{width}_{window}_{shift}", () => back));
        x = b.Add(x, LayerNorm(o, p + "norm1"));
        var m = b.Linear(b.Unary("Gelu", b.Linear(x, p + "mlp.up.weight", p + "mlp.up.bias")), p + "mlp.down.weight", p + "mlp.down.bias");
        return b.Add(x, LayerNorm(m, p + "norm2"));
    }

    // The continuous position bias [1, heads, N, N]: 16 · sigmoid(fc2(relu(fc1(coords)))) of every (query, key) pair's relative coordinates.
    private Value PositionBias(string p, int headCount, int window, int pretrained)
    {
        int side = (2 * window) - 1;
        var coords = constants.F32($"swinv2_coords_{window}_{pretrained}", new Shape(side * side, 2), () => Coordinates(window, pretrained));
        var table = b.Linear(b.Unary("Relu", b.Linear(coords, p + "attn.cpb.fc1.weight", p + "attn.cpb.fc1.bias")), p + "attn.cpb.fc2.weight");
        int n = window * window;
        var bias = b.Gather(table, constants.I32($"swin_rel_index_{window}", () => SwinWindows.RelativeIndex(window)));
        bias = b.Contiguous(b.Permute(b.Reshape(bias, n, n, headCount), 2, 0, 1));
        return b.Reshape(b.Scale(b.Unary("Sigmoid", bias), 16f), 1, headCount, n, n);
    }

    /// <summary>
    /// Swinv2SelfAttention.create_coords_table_and_index: the (dy, dx) of every relative offset, divided by the pretrained window less one (or the window less one),
    /// times 8, then sign(v) · log2(|v| + 1) / log2(8). Rows in (dy, dx) order, as <see cref="SwinWindows.RelativeIndex"/> addresses them.
    /// </summary>
    internal static float[] Coordinates(int window, int pretrained)
    {
        int side = (2 * window) - 1;
        var table = new float[side * side * 2];
        float divisor = pretrained > 0 ? pretrained - 1 : window > 1 ? window - 1 : 1;
        for (int i = 0; i < side; i++)
        {
            for (int j = 0; j < side; j++)
            {
                float dy = i - (window - 1);
                float dx = j - (window - 1);
                table[((i * side) + j) * 2] = LogSpaced(dy / divisor * 8f);
                table[(((i * side) + j) * 2) + 1] = LogSpaced(dx / divisor * 8f);
            }
        }

        return table;

        static float LogSpaced(float v) => MathF.Sign(v) * MathF.Log2(MathF.Abs(v) + 1f) / 3f;
    }

    // Patch merging: the cells (0, 0), (1, 0), (0, 1), (1, 1) of every 2 x 2 neighbourhood side by side, reduced to twice the channels, then normalized.
    private Value Merge(Value x, string p, int height, int width, int c)
    {
        long hh = height / 2;
        long hw = width / 2;
        var grid = b.Reshape(x, hh, 2, hw, 2, c);
        var parts = new Value[4];
        for (int col = 0; col < 2; col++)
        {
            for (int row = 0; row < 2; row++)
            {
                parts[(col * 2) + row] = b.Reshape(b.Slice(b.Slice(grid, 1, row, 1), 3, col, 1), hh * hw, c);
            }
        }

        return LayerNorm(b.Linear(b.Concat(1, parts), p + "reduction.weight"), p + "norm");
    }

    private Value LayerNorm(Value x, string name)
        => b.Emit1("LayerNorm", [x, b.Weight(name + ".weight"), b.Weight(name + ".bias")], Attributes.From(("eps", eps)));

    private Value Rows(Value map, int channels, int height, int width)
        => b.Reshape(b.Contiguous(b.Permute(map, 0, 2, 3, 1)), (long)height * width, channels);

    private Value Map(Value rows, int channels, int height, int width)
        => b.Contiguous(b.Permute(b.Reshape(rows, 1, height, width, channels), 0, 3, 1, 2));
}
