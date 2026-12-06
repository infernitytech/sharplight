namespace Sharplight.Graph.Optimization;

internal sealed partial class QuantizedProducts
{
    /// <summary>Smallest scale of <see cref="RewriteRequantize"/>: q · s stays a normal f32 for every nonzero code.</summary>
    private const double MinRequantizeScale = 1e-30;

    /// <summary>Largest scale of <see cref="RewriteRequantize"/>: q · s stays finite for every code.</summary>
    private const double MaxRequantizeScale = 1e30;

    /// <summary>
    /// A requantization with the same scale (#1903): <c>Clip(Round(Relu(Clip(Round(x / s), lo₁, hi₁) · s) / s), lo₂, hi₂)</c> (the
    /// <c>Relu</c> optional; the dequantize a <c>Mul</c> by s or a <c>Scale</c> by s, s a one-element f32 constant in [1e-30, 1e30], bit-identical in
    /// both places) becomes <c>Clip(Round(x / s), lo, hi)</c> with [lo, hi] the intersection of [lo₁, hi₁], [0, ∞) for the
    /// <c>Relu</c> and [lo₂, hi₂]. Every int8 conv / product of a QDQ CNN ends in this chain (output quantize, dequantize, ReLU, quantize again);
    /// the backends fuse it into the producer's store, where it cost a second division, rounding and clamp per value (ResNet's stem, #1790).
    /// </summary>
    /// <remarks>
    /// Exact: for an integer q with |q| ≤ 128, q · s rounded to f32 is q · s · (1 + ε) with |ε| ≤ 2⁻²⁴, so its quotient by s (rounded,
    /// or a reciprocal multiply with a correction) stays within 2⁻¹⁵ of q and rounds to q; ReLU commutes with the positive scale. So the
    /// second quantize returns clamp(max(q, 0), lo₂, hi₂), and clamps compose to one clamp while their intervals overlap (an empty
    /// intersection keeps the chain). Bounds stay integers inside the first clip's int8 range, so <see cref="IsInt8"/> still holds.
    /// </remarks>
    /// <returns>True when the clip was rewritten.</returns>
    private static bool RewriteRequantize(Node n, GraphRewriter rewriter)
    {
        if (n.Op.Name != "Clip" || n.Inputs.Length != 1 || n.Outputs.Length != 1 || n.Writes.Length > 0 || !IsInt8(n.Output)
            || PatternValues.Producer(n.Inputs[0], "Round") is not { Inputs.Length: 1 } round
            || PatternValues.Producer(round.Inputs[0], "Div") is not { Inputs.Length: 2 } div || !round.Inputs[0].Shape.Equals(n.Output.Shape)
            || PatternValues.ScalarOperand(div, out int dividend) is not { } s || dividend != 0 || !(s >= MinRequantizeScale && s <= MaxRequantizeScale)
            || div.Inputs[1].Type != Tensors.DataType.F32 || !div.Inputs[0].Shape.Equals(n.Output.Shape))
        {
            return false;
        }

        double lo = n.Attributes.Get("min", float.NegativeInfinity);
        double hi = n.Attributes.Get("max", float.PositiveInfinity);
        var dequantized = div.Inputs[0];
        if (PatternValues.Producer(dequantized, "Relu") is { Inputs.Length: 1, Outputs.Length: 1 } relu && relu.Attributes.Count == 0
            && relu.Inputs[0].Shape.Equals(dequantized.Shape))
        {
            lo = Math.Max(lo, 0);
            dequantized = relu.Inputs[0];
        }

        if (IntegerActivations(dequantized) is not var (codes, scale) || scale != (float)s || !codes.Shape.Equals(n.Output.Shape)
            || PatternValues.Producer(codes, "Clip") is not { Inputs.Length: 1 } first
            || PatternValues.Producer(first.Inputs[0], "Round") is null)
        {
            return false;
        }

        // Both constants f32 (IntegerActivations reads the dequantize's scale as an f32): bit-identical divisor and multiplier.
        if (dequantized.Producer!.Op.Name == "Mul" && dequantized.Producer.Inputs.Any(v => v != codes && v.Type != Tensors.DataType.F32))
        {
            return false;
        }

        lo = Math.Max(lo, first.Attributes.Get("min", float.NegativeInfinity));
        hi = Math.Min(hi, first.Attributes.Get("max", float.PositiveInfinity));
        if (lo > hi)
        {
            return false;
        }

        var attributes = first.Attributes.With("min", (float)lo).With("max", (float)hi);
        return new NodeEmitter(rewriter, n).Finish(first.Op, attributes, first.Inputs[0]);
    }
}
