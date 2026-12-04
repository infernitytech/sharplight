using Sharplight.Graph;

namespace Sharplight.Architectures;

/// <summary>
/// The convolution of the CNN graph builders with its optional bias and inference-time batch normalization (#1527): weights
/// <c>{name}.weight</c>, optionally <c>{name}.bias</c>, and optionally the normalization as <c>{name}.norm.scale</c> / <c>{name}.norm.shift</c>
/// (per output channel, [O, 1, 1]; importers write them with <c>Models.BatchNormValues.Weights</c>), applied as <c>y · scale + shift</c> after
/// the convolution. The graph optimizer folds that multiplication and addition into the convolution's weight and bias
/// (<c>Graph.Optimization.BatchNormFolding</c>). Packages written before #1527 store the folded weight and bias and no normalization; they
/// build to the same graph as before.
/// </summary>
internal static class ConvNormalization
{
    /// <summary>The name suffix of a convolution's normalization (<c>{name}.norm</c>, weights <c>.scale</c> and <c>.shift</c>).</summary>
    public const string Suffix = ".norm";

    /// <summary>
    /// A convolution of <paramref name="x"/> with <c>{name}.weight</c>, <c>{name}.bias</c> when the model has it, then the normalization
    /// <c>{name}.norm.*</c> when the model has it (<see cref="Normalize"/>).
    /// </summary>
    /// <param name="b">The graph builder.</param>
    /// <param name="x">The input [N, I, H, W].</param>
    /// <param name="name">The convolution's name (without <c>.weight</c>).</param>
    /// <param name="attributes">The convolution's attributes (strides, pads, groups, ...).</param>
    public static Value Conv(GraphBuilder b, Value x, string name, Attributes attributes)
    {
        var weight = b.Weight(name + ".weight");
        Value[] inputs = b.TryWeight(name + ".bias") is { } bias ? [x, weight, bias] : [x, weight];
        return Normalize(b, b.Emit1("Conv", inputs, attributes), name);
    }

    /// <summary>
    /// <c><paramref name="y"/> · {name}.norm.scale + {name}.norm.shift</c> when the model has the normalization, else <paramref name="y"/>.
    /// </summary>
    /// <param name="b">The graph builder.</param>
    /// <param name="y">The convolution's output.</param>
    /// <param name="name">The convolution's name.</param>
    public static Value Normalize(GraphBuilder b, Value y, string name)
    {
        if (b.TryWeight(name + Suffix + ".scale") is not { } scale)
        {
            return y;
        }

        return b.Add(b.Mul(y, scale), b.Weight(name + Suffix + ".shift"));
    }
}
