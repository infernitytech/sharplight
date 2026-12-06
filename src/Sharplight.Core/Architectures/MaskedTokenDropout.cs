using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// ESM's token dropout at inference (<c>{arch}.token_dropout.mask_id</c> and <c>.ratio</c>): the embeddings of mask tokens are zeroed and every
/// embedding of a sequence is scaled by (1 − ratio) / (1 − the sequence's share of mask tokens), so the input statistics match training, where
/// that share of the tokens was masked out. In a packed batch each row reads its own sequence's mask count from a running sum of the mask
/// flags at the ends of its <see cref="Models.InputRole.RowSpans"/> entry (a bidirectional encoder's row span is its whole sequence).
/// </summary>
internal static class MaskedTokenDropout
{
    /// <summary>Applies the token dropout to the token embeddings <paramref name="x"/> [T, H] of the packed <paramref name="tokens"/> [T].</summary>
    /// <param name="b">The graph being built.</param>
    /// <param name="x">The token embeddings [T, H].</param>
    /// <param name="tokens">The token ids [T] (i32).</param>
    /// <param name="rowSpans">The row spans [T, 2] (first row and row count of each row's sequence).</param>
    /// <param name="maskId">The mask token id.</param>
    /// <param name="ratio">The share of tokens masked during training (ESM: 0.15 · 0.8).</param>
    public static Value Apply(GraphBuilder b, Value x, Value tokens, Value rowSpans, int maskId, float ratio)
    {
        using var _ = b.Group("token_dropout");
        var f32 = Attributes.From(("type", "f32"));
        var i32 = Attributes.From(("type", "i32"));
        var mask = b.Constant("token_dropout.mask_id", DataType.F32, new Shape(1), BitConverter.GetBytes((float)maskId));
        var isMask = b.Binary("Equal", b.Reshape(b.Emit1("Cast", [tokens], f32), 0, 1), mask, "is_mask");               // [T, 1]
        var running = b.Emit1("CumSum", [isMask], Attributes.From(("axis", 0L)), "mask_running");                        // [T, 1]
        var first = b.Emit1("Cast", [b.Slice(rowSpans, 1, 0, 1)], f32);                                                  // [T, 1]
        var count = b.Emit1("Cast", [b.Slice(rowSpans, 1, 1, 1)], f32);                                                  // [T, 1]
        var firstRow = b.Reshape(b.Emit1("Cast", [first], i32), 0);
        var lastRow = b.Reshape(b.Emit1("Cast", [b.Scale(b.Add(first, count), 1f, -1f)], i32), 0);
        // Mask tokens of the row's sequence: running[last] − running[first] + isMask[first].
        var masked = b.Add(b.Sub(b.Gather(running, lastRow), b.Gather(running, firstRow)), b.Gather(isMask, firstRow), "sequence_masks");
        var unmasked = b.Scale(b.Binary("Div", masked, count), -1f, 1f);                                                // 1 − observed ratio
        var factor = b.Binary("Div", b.Scale(isMask, 0f, 1f - ratio), unmasked);                                         // (1 − ratio) / (1 − observed)
        var keep = b.Scale(isMask, -1f, 1f);                                                                             // 0 on mask tokens
        return b.Mul(x, b.Mul(keep, factor), "inp_token_dropout");
    }
}
