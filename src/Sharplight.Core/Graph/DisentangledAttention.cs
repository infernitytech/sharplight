namespace Sharplight.Graph;

/// <summary>
/// The disentangled relative position bias of an <c>Attention</c> node (DeBERTa's content-to-position and position-to-content terms).
/// With <see cref="IndexAttribute"/> set, the node's last input is the bias, f32 [T, H, 2W]: for every row and query head the c2p row
/// (W columns: the row's query against the W projected relative embeddings) followed by the p2c row (the row's key against them). The
/// score of query row t and key row j of head h gains <c>bias[t, h, c] + bias[j, h, W + c]</c>, where c = index[clamp(t − j, −R, R) + R]
/// is the column of their distance. Only self-attention (as many key rows as query rows, row distances as position distances: dense
/// rows, packed sequences with i32 spans, or the batched form with as many key as query rows per sequence) takes it; the bias is added after <c>scale</c>, so it comes scaled.
/// </summary>
public static class DisentangledAttention
{
    /// <summary>Attribute: the column table, 2R + 1 entries (long[] or int[]) in [0, W) for the distances −R..R (query row − key row).</summary>
    public const string IndexAttribute = "disentangled_index";

    /// <summary>The column table of an Attention node, or null when it has no disentangled bias.</summary>
    /// <param name="node">An Attention node.</param>
    public static long[]? Index(Node node) => node.Attributes.Has(IndexAttribute) ? node.Attributes.Get<long[]>(IndexAttribute) : null;

    /// <summary>The inputs of an Attention node before its optional disentangled bias (3, or 4 with spans or a mask).</summary>
    /// <param name="node">An Attention node.</param>
    public static int LeadingInputs(Node node) => node.Inputs.Length - (node.Attributes.Has(IndexAttribute) ? 1 : 0);
}
