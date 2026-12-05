using System.Globalization;
using Sharplight.Graph;

namespace Sharplight.Architectures;

/// <summary>
/// PP-LCNetV3 backbones (the PP-OCRv5 mobile detector and recognizer) over [1, 3, H, W] with every re-parameterizable layer folded at import into one
/// convolution: <c>{prefix}stem</c> (with its batch norm as <c>.norm.scale</c> / <c>.shift</c>, <see cref="ConvNormalization"/>; packages before #1552 store it folded; no activation), then per block s, layer l a depthwise <c>{prefix}blocks.{s}.{l}.dw</c> and a pointwise
/// <c>{prefix}blocks.{s}.{l}.pw</c> convolution (the k x k, 1 x 1 and identity branches with their batch norms and the learnable affine block summed into one
/// <c>.weight</c> / <c>.bias</c>), each followed by hard-swish and the activation's learnable affine block (<c>.act_scale</c>, <c>.act_bias</c>, [1]) except a
/// depthwise layer with the plain stride 2, and an optional squeeze-and-excitation <c>{prefix}blocks.{s}.{l}.se.{0,1}</c> (ReLU, hard-sigmoid) between them.
/// The original PP-LCNet (the text-line orientation classifier, #806) is the same network with plain convolutions: hard-swish without an affine block
/// (no <c>.act_scale</c> weights) after every layer, the stem's included (<c>activatedStem</c>).
/// </summary>
internal static class PpLcNetV3Backbone
{
    /// <summary>One layer of the layout: the depthwise stride (height, width) and whether the depthwise layer is activated.</summary>
    /// <param name="StrideH">Depthwise stride along the height.</param>
    /// <param name="StrideW">Depthwise stride along the width.</param>
    /// <param name="Activated">False only for transformers' integer stride 2, whose depthwise output skips the activation.</param>
    internal readonly record struct Layer(int StrideH, int StrideW, bool Activated);

    /// <summary>
    /// Parses the layout written by the importer: blocks separated by <c>|</c>, layers by <c>,</c>, each layer <c>{h}x{w}</c> plus <c>a</c> (activated) or
    /// <c>n</c> (not), e.g. <c>1x1a|2x2n,1x1a</c>.
    /// </summary>
    /// <param name="layout">The layout text.</param>
    public static Layer[][] Parse(string layout)
        => [.. layout.Split('|').Select(block => block.Split(',').Select(layer =>
        {
            int x = layer.IndexOf('x', StringComparison.Ordinal);
            return new Layer(int.Parse(layer[..x], CultureInfo.InvariantCulture), int.Parse(layer[(x + 1)..^1], CultureInfo.InvariantCulture), layer[^1] == 'a');
        }).ToArray())];

    /// <summary>Writes a layout in the form <see cref="Parse"/> reads.</summary>
    /// <param name="blocks">The layers of each block.</param>
    public static string Format(IEnumerable<IEnumerable<Layer>> blocks)
        => string.Join('|', blocks.Select(block => string.Join(',', block.Select(l => string.Create(CultureInfo.InvariantCulture, $"{l.StrideH}x{l.StrideW}{(l.Activated ? 'a' : 'n')}")))));

    /// <summary>Builds the backbone and returns every block's output.</summary>
    /// <param name="b">The graph builder.</param>
    /// <param name="image">The input [1, 3, H, W].</param>
    /// <param name="prefix">Weight name prefix.</param>
    /// <param name="layout">The layers of each block.</param>
    /// <param name="activatedStem">Whether hard-swish follows the stem (PP-LCNet; PP-LCNetV3's stem has no activation).</param>
    public static Value[] Build(GraphBuilder b, Value image, string prefix, Layer[][] layout, bool activatedStem = false)
    {
        var x = Conv(b, image, prefix + "stem", (2, 2), 1);
        if (activatedStem)
        {
            x = Activate(b, x, prefix + "stem");
        }

        var outputs = new Value[layout.Length];
        for (int s = 0; s < layout.Length; s++)
        {
            for (int l = 0; l < layout[s].Length; l++)
            {
                var layer = layout[s][l];
                string name = $"{prefix}blocks.{s}.{l}.";
                long channels = x.Shape[1].Fixed;
                x = Conv(b, x, name + "dw", (layer.StrideH, layer.StrideW), (int)channels);
                if (layer.Activated)
                {
                    x = Activate(b, x, name + "dw");
                }

                if (b.TryWeight(name + "se.0.weight") is not null)
                {
                    var pooled = b.Emit1("Reduce", [x], Attributes.From(("mode", "mean"), ("axes", new long[] { 2, 3 }), ("keepdims", true)));
                    var squeezed = b.Unary("Relu", Conv(b, pooled, name + "se.0", (1, 1), 1));
                    var gate = b.Emit1("HardSigmoid", [Conv(b, squeezed, name + "se.1", (1, 1), 1)], Attributes.From(("alpha", 1f / 6f), ("beta", 0.5f)));
                    x = b.Mul(x, gate);
                }

                x = Activate(b, Conv(b, x, name + "pw", (1, 1), 1), name + "pw");
            }

            outputs[s] = x;
        }

        return outputs;
    }

    // Hard-swish, then the activation's learnable affine block where the layer has one.
    private static Value Activate(GraphBuilder b, Value x, string name)
        => b.TryWeight(name + ".act_scale") is { } scale
            ? b.Add(b.Mul(b.Unary("HardSwish", x), scale), b.Weight(name + ".act_bias"))
            : b.Unary("HardSwish", x);

    /// <summary>
    /// A convolution with its optional bias and batch normalization (<see cref="ConvNormalization.Normalize"/>); the padding is half the kernel per
    /// axis, the kernel taken from the weight.
    /// </summary>
    internal static Value Conv(GraphBuilder b, Value x, string name, (int H, int W) stride, int groups)
    {
        var weight = b.Weight(name + ".weight");
        long padH = weight.Shape[2].Fixed / 2;
        long padW = weight.Shape[3].Fixed / 2;
        var inputs = b.TryWeight(name + ".bias") is { } bias ? new[] { x, weight, bias } : [x, weight];
        var y = b.Emit1("Conv", inputs, Attributes.From(("strides", new long[] { stride.H, stride.W }), ("pads", new long[] { padH, padW, padH, padW }), ("groups", (long)groups)));
        return ConvNormalization.Normalize(b, y, name);
    }
}
