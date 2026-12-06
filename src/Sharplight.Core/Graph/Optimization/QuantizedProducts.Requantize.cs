using Sharplight.Runtime;

namespace Sharplight.Graph.Optimization;

internal sealed partial class QuantizedProducts
{
    /// <summary>
    /// True (<c>SHARPLIGHT_QDQ_POOLED_CODES=1</c>, default off) when max-pooled codes count as int8 codes (<see cref="CodesOf"/>) and their
    /// requantization with the same scale drops (#1929). Off by default: the GPUs' int8 lowering keeps the post-pool QDQ as the group that
    /// folds the pool (#1735) and, on CUDA, the stem's store (#1904); without that group the pool runs on its own and the next int8 conv
    /// stages its input. On once the lowering folds a pool whose codes int8 convolutions read directly.
    /// </summary>
    internal static bool PooledCodesEnabled => PooledCodesOverride.Value ?? FeatureToggles.ReadBool("SHARPLIGHT_QDQ_POOLED_CODES") ?? false;

    /// <summary>Tests: <see cref="PooledCodesEnabled"/> for the current async flow (feature toggles are read once per process).</summary>
    internal static readonly AsyncLocal<bool?> PooledCodesOverride = new();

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
    /// <para>
    /// Codes that reach the dequantize through a max pool or layout ops (#1929, <see cref="CodesOf"/>: ResNet's stem, conv → Q → max pool
    /// (<see cref="RewriteMaxPool"/>) → DQ → Q → int8 conv) are integers in the first clip's bounds (and 0 behind a zero padding), so the same
    /// argument makes the chain return them clamped to [lo₂, hi₂] (and to [0, ∞) for the <c>Relu</c>). When those bounds hold every code, the
    /// codes replace the chain's output; otherwise it stays.
    /// </para>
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
            || CodesOf(codes) is not var (first, padded) || PatternValues.Producer(first.Inputs[0], "Round") is null)
        {
            return false;
        }

        // Both constants f32 (IntegerActivations reads the dequantize's scale as an f32): bit-identical divisor and multiplier.
        if (dequantized.Producer!.Op.Name == "Mul" && dequantized.Producer.Inputs.Any(v => v != codes && v.Type != Tensors.DataType.F32))
        {
            return false;
        }

        double firstLo = first.Attributes.Get("min", float.NegativeInfinity);
        double firstHi = first.Attributes.Get("max", float.PositiveInfinity);
        if (first.Output != codes)
        {
            // Codes behind a max pool or layout ops (#1929): requantizing them returns them clamped to [lo, hi]. Only bounds that every code
            // already meets drop the chain (the codes themselves take its place); a narrower clamp keeps it.
            double codesLo = padded ? Math.Min(firstLo, 0) : firstLo;
            double codesHi = padded ? Math.Max(firstHi, 0) : firstHi;
            if (!PooledCodesEnabled || lo > codesLo || hi < codesHi || !rewriter.CanSubstitute(n.Output, codes))
            {
                return false;
            }

            rewriter.Substitute(n.Output, codes);
            return true;
        }

        lo = Math.Max(lo, firstLo);
        hi = Math.Min(hi, firstHi);
        if (lo > hi)
        {
            return false;
        }

        var attributes = first.Attributes.With("min", (float)lo).With("max", (float)hi);
        return new NodeEmitter(rewriter, n).Finish(first.Op, attributes, first.Inputs[0]);
    }
}
