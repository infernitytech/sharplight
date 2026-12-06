namespace Sharplight.Graph.Optimization;

internal sealed partial class QuantizedProducts
{
    /// <summary>
    /// A 2-D max pool of fake-quantized activations (#1735): <c>Pool(Clip(Round(·)) · s)</c> with s &gt; 0 (<see cref="IntegerActivations"/>)
    /// becomes <c>Pool(Clip(Round(·))) · s</c>, so the pool reads the codes (ResNet's stem: Relu → Q → DQ → MaxPool → Q → DQ → int8 conv).
    /// Multiplying by a positive f32 is monotone, so the maximum of the scaled codes is the scaled maximum of the codes, bit for bit; only a
    /// window without any input tap would differ (the pool's lowest value times s), so every output position must cover at least one input
    /// position. Backends then keep the codes in their int8 form up to the pool (the int8 convolution's store, the pool reading int8).
    /// </summary>
    /// <returns>True when the pool was rewritten.</returns>
    private static bool RewriteMaxPool(Node n, GraphRewriter rewriter)
    {
        if (!IsCoveringMaxPool(n) || n.Inputs[0].Producer is not { } scaling || IntegerActivations(n.Inputs[0]) is not var (codes, _))
        {
            return false;
        }

        var e = new NodeEmitter(rewriter, n);
        var pooled = e.Insert(n.Op, n.Attributes, codes);
        var inputs = scaling.Inputs.Select(v => v == codes ? pooled : v).ToArray();
        return e.Finish(scaling.Op, scaling.Attributes, inputs);
    }

    /// <summary>
    /// Whether <paramref name="n"/> is a 2-D max pool [N, C, H, W] → [N, C, HO, WO] with fixed spatial sizes whose every output window covers at
    /// least one input position: then each output value is one of its input's values (a window without taps would be the pool's lowest value),
    /// and the pool commutes with every monotone elementwise map (a positive scale, a clamp, a rounding).
    /// </summary>
    internal static bool IsCoveringMaxPool(Node n)
    {
        if (n.Op.Name != "Pool" || n.Inputs.Length != 1 || n.Outputs.Length != 1 || n.Writes.Length > 0 || n.Attributes.Get("mode", "max") != "max"
            || n.Inputs[0] is not { Rank: 4 } x || n.Output.Rank != 4 || x.Shape.Dims.Skip(2).Any(d => d.IsSymbolic)
            || n.Output.Shape.Dims.Skip(2).Any(d => d.IsSymbolic) || !n.Attributes.Has("kernel"))
        {
            return false;
        }

        long[] kernel = n.Attributes.Get<long[]>("kernel");
        long[] strides = n.Attributes.Get("strides", new long[] { 1, 1 });
        long[] pads = n.Attributes.Get("pads", new long[] { 0, 0, 0, 0 });
        long[] dilations = n.Attributes.Get("dilations", new long[] { 1, 1 });
        return kernel.Length == 2 && strides.Length == 2 && pads.Length == 4 && dilations.Length == 2
               && EveryWindowCovers(x.Shape[2].Fixed, n.Output.Shape[2].Fixed, kernel[0], strides[0], pads[0], dilations[0])
               && EveryWindowCovers(x.Shape[3].Fixed, n.Output.Shape[3].Fixed, kernel[1], strides[1], pads[1], dilations[1]);
    }

    /// <summary>Whether every one of <paramref name="outputs"/> window positions along an axis of <paramref name="size"/> has an input tap.</summary>
    private static bool EveryWindowCovers(long size, long outputs, long kernel, long stride, long pad, long dilation)
    {
        for (long o = 0; o < outputs; o++)
        {
            long start = o * stride - pad;
            bool covered = false;
            for (long k = 0; k < kernel && !covered; k++)
            {
                long i = start + k * dilation;
                covered = i >= 0 && i < size;
            }

            if (!covered)
            {
                return false;
            }
        }

        return true;
    }
}
