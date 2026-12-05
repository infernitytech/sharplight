using System.Globalization;
using Sharplight.Graph;

namespace Sharplight.Architectures;

/// <summary>
/// PP-LCNetV4 backbones (the PP-OCRv6 recognizers, #859) over [1, 3, H, W], every batch norm a <c>{conv}.norm.scale</c> / <c>.shift</c> after its convolution (<see cref="ConvNormalization"/>; folded at import before #1552). The stem is either HGNetV2's
/// (<c>large</c>: <c>{prefix}stem.{stem1,stem2a,stem2b,stem3,stem4}</c>, ReLU, <see cref="HgNetV2Backbone.Stem"/>) or <c>small</c>: <c>{prefix}stem.conv1</c>
/// (3 x 3, stride 2), GELU, <c>{prefix}stem.conv2</c> (3 x 3, stride 2). Per block s, layer l: the depthwise token convolution <c>{prefix}blocks.{s}.{l}.dw</c>
/// (no activation), an optional squeeze-and-excitation <c>.se.{0,1}</c> (ReLU, hard-sigmoid), then the channel MLP <c>.pw1</c> (1 x 1, twice the channels), GELU,
/// <c>.pw2</c> (1 x 1); the MLP's input is added to its output where the layout marks the layer residual (transformers: same channels and integer stride 1).
/// </summary>
internal static class PpLcNetV4Backbone
{
    /// <summary>One layer of the layout: the depthwise stride (height, width) and whether the channel MLP is residual.</summary>
    /// <param name="StrideH">Depthwise stride along the height.</param>
    /// <param name="StrideW">Depthwise stride along the width.</param>
    /// <param name="Residual">Whether the channel MLP's input is added to its output.</param>
    internal readonly record struct Layer(int StrideH, int StrideW, bool Residual);

    /// <summary>
    /// Parses the layout written by the importer: blocks separated by <c>|</c>, layers by <c>,</c>, each layer <c>{h}x{w}</c> plus <c>r</c> (residual) or
    /// <c>p</c> (plain), e.g. <c>1x1r|2x1p,1x1r</c>.
    /// </summary>
    /// <param name="layout">The layout text.</param>
    public static Layer[][] Parse(string layout)
        => [.. layout.Split('|').Select(block => block.Split(',').Select(layer =>
        {
            int x = layer.IndexOf('x', StringComparison.Ordinal);
            return new Layer(int.Parse(layer[..x], CultureInfo.InvariantCulture), int.Parse(layer[(x + 1)..^1], CultureInfo.InvariantCulture), layer[^1] == 'r');
        }).ToArray())];

    /// <summary>Writes a layout in the form <see cref="Parse"/> reads.</summary>
    /// <param name="blocks">The layers of each block.</param>
    public static string Format(IEnumerable<IEnumerable<Layer>> blocks)
        => string.Join('|', blocks.Select(block => string.Join(',', block.Select(l => string.Create(CultureInfo.InvariantCulture, $"{l.StrideH}x{l.StrideW}{(l.Residual ? 'r' : 'p')}")))));

    /// <summary>Builds the backbone and returns every block's output.</summary>
    /// <param name="b">The graph builder.</param>
    /// <param name="image">The input [1, 3, H, W].</param>
    /// <param name="prefix">Weight name prefix.</param>
    /// <param name="stem"><c>large</c> or <c>small</c>.</param>
    /// <param name="stemStrides">The large stem's strides (null: HGNetV2's default).</param>
    /// <param name="layout">The layers of each block.</param>
    public static Value[] Build(GraphBuilder b, Value image, string prefix, string stem, (int H, int W)[]? stemStrides, Layer[][] layout)
    {
        var x = stem switch
        {
            "large" => HgNetV2Backbone.Stem(b, image, prefix + "stem.", stemStrides),
            "small" => PpLcNetV3Backbone.Conv(b, b.Unary("Gelu", PpLcNetV3Backbone.Conv(b, image, prefix + "stem.conv1", (2, 2), 1)), prefix + "stem.conv2", (2, 2), 1),
            _ => throw new NotSupportedException($"PP-LCNetV4 stem '{stem}' is not supported."),
        };
        var outputs = new Value[layout.Length];
        for (int s = 0; s < layout.Length; s++)
        {
            for (int l = 0; l < layout[s].Length; l++)
            {
                var layer = layout[s][l];
                string name = $"{prefix}blocks.{s}.{l}.";
                x = PpLcNetV3Backbone.Conv(b, x, name + "dw", (layer.StrideH, layer.StrideW), (int)x.Shape[1].Fixed);
                if (b.TryWeight(name + "se.0.weight") is not null)
                {
                    var pooled = b.Emit1("Reduce", [x], Attributes.From(("mode", "mean"), ("axes", new long[] { 2, 3 }), ("keepdims", true)));
                    var squeezed = b.Unary("Relu", PpLcNetV3Backbone.Conv(b, pooled, name + "se.0", (1, 1), 1));
                    var gate = b.Emit1("HardSigmoid", [PpLcNetV3Backbone.Conv(b, squeezed, name + "se.1", (1, 1), 1)], Attributes.From(("alpha", 1f / 6f), ("beta", 0.5f)));
                    x = b.Mul(x, gate);
                }

                var y = PpLcNetV3Backbone.Conv(b, b.Unary("Gelu", PpLcNetV3Backbone.Conv(b, x, name + "pw1", (1, 1), 1)), name + "pw2", (1, 1), 1);
                x = layer.Residual ? b.Add(x, y) : y;
            }

            outputs[s] = x;
        }

        return outputs;
    }
}
