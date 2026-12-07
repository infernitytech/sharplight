using Sharplight.Tensors;

namespace Sharplight.Graph;

/// <summary>
/// Prefix spans of <see cref="StandardOps.Attention"/> (#2074): the packed-sequence spans input as i32 [T, 4] = (prefix first row, prefix
/// row count, own first row, own row count) per query row instead of [T, 2]. A row sees the keys of both spans (with <c>causal</c> only rows
/// up to itself), so rows of several packed sequences can share rows placed once in the pass, e.g. a reranker's instruction and query in
/// front of every candidate document. The two spans of a row must not overlap. Self-attention without a window, ALiBi, position bias,
/// disentangled bias or lookahead.
/// </summary>
internal static class PrefixSpans
{
    /// <summary>Columns of a prefix-spans table.</summary>
    public const int Columns = 4;

    /// <summary>Whether the Attention node <paramref name="node"/> takes prefix spans [T, 4].</summary>
    public static bool Has(Node node)
        => node.Op == StandardOps.Attention && DisentangledAttention.LeadingInputs(node) > 3 && node.Inputs[3] is { Rank: 2 } spans
           && spans.Type == DataType.I32 && spans.Shape[1] == Dim.Of(Columns);

    /// <summary>Why the prefix spans of <paramref name="node"/> are not valid, or null (also when it has none).</summary>
    public static string? Invalid(Node node)
    {
        if (!Has(node))
        {
            return null;
        }

        var a = node.Attributes;
        return a.Get("window", 0) > 0 || a.Get<float[]?>("alibi_slopes", null) is not null || a.Get<float[]?>("position_bias", null) is not null
               || DisentangledAttention.Index(node) is not null || BatchedAttention.SequenceRows(node) > 0 || node.Inputs[0].Shape[0] != node.Inputs[1].Shape[0]
            ? "Attention: prefix spans [T, 4] need self-attention without a window, ALiBi, position bias, disentangled bias or the batched form"
            : null;
    }
}
