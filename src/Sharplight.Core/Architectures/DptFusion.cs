using Sharplight.Graph;

namespace Sharplight.Architectures;

/// <summary>The DPT feature fusion block shared by the Depth Anything 3 and VGGT heads (<c>scratch.refinenetN</c> weights).</summary>
internal static class DptFusion
{
    /// <summary>
    /// The lateral residual unit added to the top branch, a residual unit, bilinear resize (corners aligned) to <paramref name="size"/> and the
    /// 1x1 <c>out_conv</c>.
    /// </summary>
    /// <param name="b">The graph builder.</param>
    /// <param name="p">The block's weight prefix (without a trailing dot).</param>
    /// <param name="top">The branch coming from the smaller map.</param>
    /// <param name="lateral">The reassembled map of this level; <see langword="null"/> for the first (smallest) level.</param>
    /// <param name="size">The output size.</param>
    /// <param name="rectifiedSkip">
    /// Whether the residual units' skip connection adds the ReLU-rectified input (VGGT's in-place ReLU) instead of the raw input (Depth Anything 3).
    /// </param>
    public static Value Fusion(GraphBuilder b, string p, Value top, Value? lateral, (int H, int W) size, bool rectifiedSkip)
    {
        var y = top;
        if (lateral is not null)
        {
            y = b.Add(y, ResidualUnit(b, lateral, p + ".resConfUnit1.", rectifiedSkip));
        }

        y = ResidualUnit(b, y, p + ".resConfUnit2.", rectifiedSkip);
        return b.Conv2dModule(Resize(b, y, size), p + ".out_conv", 1, 0);
    }

    /// <summary>Bilinear resize with aligned corners (<c>F.interpolate(..., align_corners=True)</c>).</summary>
    /// <param name="b">The graph builder.</param>
    /// <param name="x">The NCHW input.</param>
    /// <param name="size">The output size.</param>
    public static Value Resize(GraphBuilder b, Value x, (int H, int W) size)
        => b.Emit1("Resize", [x], Attributes.From(("size", new long[] { size.H, size.W }), ("mode", "linear"), ("coord", "align_corners")));

    private static Value ResidualUnit(GraphBuilder b, Value x, string p, bool rectifiedSkip)
    {
        var rectified = b.Unary("Relu", x);
        var y = b.Conv2dModule(rectified, p + "conv1", 1, 1);
        y = b.Conv2dModule(b.Unary("Relu", y), p + "conv2", 1, 1);
        return b.Add(y, rectifiedSkip ? rectified : x);
    }
}
