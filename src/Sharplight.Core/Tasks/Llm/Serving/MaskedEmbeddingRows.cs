using Sharplight.Graph;

namespace Sharplight.Llm.Serving;

/// <summary>
/// Whether a graph reads its embeddings input only in the rows its embedding mask selects (#1336): then a step may upload just the embedding
/// rows up to its last media row (none in a text-only step) and leave the rest of the input's device memory stale.
/// </summary>
internal static class MaskedEmbeddingRows
{
    /// <summary>
    /// True when every use of <paramref name="embeddings"/> runs through row-local ops (elementwise, slices along the width, norms over the
    /// innermost axis) into a <c>Where</c> whose condition is <paramref name="mask"/> itself and whose selected branch it is (the form of
    /// <see cref="Architectures.MediaRows"/>). False for the older <c>tok·(1 − mask) + emb·mask</c> form (packages built before #1336): a
    /// non-finite stale value would reach the token rows there, so those graphs keep the whole upload.
    /// </summary>
    public static bool AreGated(ComputeGraph graph, Value embeddings, Value mask)
    {
        var tainted = new HashSet<Value> { embeddings };
        foreach (var n in graph.Nodes)
        {
            int first = -1;
            for (int i = 0; i < n.Inputs.Length; i++)
            {
                if (tainted.Contains(n.Inputs[i]))
                {
                    first = i;
                    break;
                }
            }

            if (first < 0)
            {
                continue;
            }

            if (n.Op.Name == "Where" && n.Inputs.Length == 3 && n.Inputs[0] == mask && first == 1 && !tainted.Contains(n.Inputs[2]))
            {
                // The gate: rows with mask 0 take the other branch.
                continue;
            }

            if (!RowLocal(n) || !n.Writes.IsEmpty)
            {
                return false;
            }

            foreach (var o in n.Outputs)
            {
                tainted.Add(o);
            }
        }

        return !graph.Outputs.Values.Any(tainted.Contains);
    }

    // Ops whose output row i depends only on row i of their inputs (rows on axis 0, as in the [T, width] embeddings input).
    private static bool RowLocal(Node n) => n.Op.Category switch
    {
        OpCategory.Elementwise => true,
        OpCategory.Reduction => n.Op.Name is "RmsNorm" or "LayerNorm" && n.Inputs[0].Rank >= 2,
        OpCategory.View => n.Op.Name == "Slice" && n.Inputs[0].Rank >= 2 && n.Attributes.Get<int>("axis") is int axis && axis != 0 && axis != -n.Inputs[0].Rank,
        _ => false,
    };
}
