using Sharplight.Tensors;

namespace Sharplight.Graph;

/// <summary>
/// The batched form of <see cref="StandardOps.Attention"/>: attributes <see cref="RowsAttribute"/> and <see cref="KeysAttribute"/>
/// split the query and key rows into equal-length sequences that attend only within themselves.
/// </summary>
public static class BatchedAttention
{
    /// <summary>Attribute: query rows per sequence (long; 0 or absent = not batched).</summary>
    public const string RowsAttribute = "sequence_rows";

    /// <summary>Attribute: key rows per sequence (long).</summary>
    public const string KeysAttribute = "sequence_keys";

    /// <summary>Query rows per sequence of an Attention node, or 0 when it is not in the batched form.</summary>
    /// <param name="node">An Attention node.</param>
    public static long SequenceRows(Node node) => node.Attributes.Get(RowsAttribute, 0L);

    /// <summary>Key rows per sequence of an Attention node in the batched form.</summary>
    /// <param name="node">An Attention node.</param>
    public static long SequenceKeys(Node node) => node.Attributes.Get(KeysAttribute, 0L);

    /// <summary>
    /// Whether the f32 mask [T, L] of a batched Attention node holds per query row only the keys of its own sequence (L =
    /// <see cref="KeysAttribute"/> columns; the other per-row form is [T, S] over every key row, of which each row reads its sequence's
    /// columns). At one sequence both forms coincide.
    /// </summary>
    /// <param name="node">An Attention node.</param>
    public static bool HasSequenceMask(Node node)
        => SequenceRows(node) > 0 && DisentangledAttention.LeadingInputs(node) == 4 && node.Inputs[3] is { Rank: 2 } mask && mask.Type == DataType.F32
           && mask.Shape[1] == Dim.Of(SequenceKeys(node));

    /// <summary>
    /// Whether the f32 mask of a batched Attention node is per query head and shared by all sequences: [Hq, R, L] (R =
    /// <see cref="RowsAttribute"/>, L = <see cref="KeysAttribute"/>), query row t of head h reading row t mod R of head h (a pair bias of
    /// ESMFold's triangle attentions, a relative position bias of windowed attention).
    /// </summary>
    /// <param name="node">An Attention node.</param>
    public static bool HasHeadMask(Node node)
        => SequenceRows(node) > 0 && DisentangledAttention.LeadingInputs(node) == 4 && node.Inputs[3] is { Rank: 3 } mask && mask.Type == DataType.F32
           && mask.Shape[0] == node.Inputs[0].Shape[1] && mask.Shape[1] == Dim.Of(SequenceRows(node)) && mask.Shape[2] == Dim.Of(SequenceKeys(node));

    /// <summary>
    /// Whether a batched Attention node is well formed: both lengths positive, no spans, causal mask, window or ALiBi, an optional f32 mask
    /// (per key row [S], per query and key row [T, S] / [T, L] or per head [Hq, R, L], <see cref="HasHeadMask"/>), and a disentangled bias only for self-attention (as many key rows as query rows
    /// per sequence). A <c>position_bias</c> and the disentangled bias measure distances within each sequence (query row t at position
    /// t mod R, key row j at j mod L; see <see cref="StandardOps.Attention"/>).
    /// </summary>
    /// <param name="node">An Attention node with <see cref="RowsAttribute"/> set.</param>
    public static bool IsValid(Node node)
    {
        var a = node.Attributes;
        bool plain = !a.Get("causal", false) && a.Get("window", 0) == 0 && a.Get<float[]?>("alibi_slopes", null) is null;
        int leading = DisentangledAttention.LeadingInputs(node);
        bool maskOk = leading == 3 || (leading == 4 && node.Inputs[3].Type == DataType.F32 && node.Inputs[3].Rank is 1 or 2) || HasHeadMask(node);
        bool disentangledOk = DisentangledAttention.Index(node) is null || SequenceRows(node) == SequenceKeys(node);
        return SequenceRows(node) > 0 && SequenceKeys(node) > 0 && plain && maskOk && disentangledOk;
    }
}
