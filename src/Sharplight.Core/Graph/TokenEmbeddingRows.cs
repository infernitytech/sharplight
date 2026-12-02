using Sharplight.Models;

namespace Sharplight.Graph;

/// <summary>
/// The range of token ids a graph accepts: the rows of the weight tables its <see cref="InputRole.TokenIds"/> input indexes (#611).
/// The embedding gathers read their table unchecked on every provider (out of bounds on a GPU can lose the context of other models in
/// the process), so callers validate ids once per request with <see cref="Check"/> instead of the kernels clamping per row.
/// </summary>
internal static class TokenEmbeddingRows
{
    /// <summary>
    /// The smallest row count of the weight tables gathered by <paramref name="graph"/>'s token-id input (directly or through reshapes);
    /// <see cref="int.MaxValue"/> when the graph has no token input or no such gather (nothing to bound).
    /// </summary>
    public static int Of(ComputeGraph graph)
    {
        if (graph.TryInput(InputRole.TokenIds) is not { } tokens)
        {
            return int.MaxValue;
        }

        var ids = new HashSet<Value> { tokens };
        long rows = long.MaxValue;
        foreach (var n in graph.Nodes)
        {
            if ((n.Op.Name == "Reshape" || n.Attributes.Get(Optimization.WeightSplitting.PieceIdsAttribute, false)) && n.Inputs.Length > 0 && ids.Contains(n.Inputs[0]))
            {
                // Reshapes of the ids, and the ids moved into a piece of a table split over several buffers (#747).
                ids.Add(n.Output);
            }
            else if (n.Op.Name == "Gather" && n.Inputs.Length >= 2 && ids.Contains(n.Inputs[1]) && n.Attributes.Has(Optimization.WeightSplitting.TableRowsAttribute))
            {
                rows = Math.Min(rows, n.Attributes.Get<long>(Optimization.WeightSplitting.TableRowsAttribute));
            }
            else if (n.Op.Name == "Gather" && n.Inputs.Length >= 2 && ids.Contains(n.Inputs[1]) && n.Inputs[0].Kind == ValueKind.Weight
                     && n.Inputs[0].Shape.Rank > 0 && !n.Inputs[0].Shape[0].IsSymbolic)
            {
                rows = Math.Min(rows, n.Inputs[0].Shape[0].Fixed);
            }
        }

        return rows >= int.MaxValue ? int.MaxValue : (int)rows;
    }

    /// <summary>Throws when an id of <paramref name="ids"/> is negative or not below <paramref name="rows"/>.</summary>
    /// <exception cref="ArgumentOutOfRangeException">An id outside [0, <paramref name="rows"/>); the message names the id and the vocabulary size.</exception>
    public static void Check(ReadOnlySpan<int> ids, int rows, string paramName)
    {
        foreach (int id in ids)
        {
            if ((uint)id >= (uint)rows)
            {
                Throw(id, rows, paramName);
            }
        }
    }

    /// <summary>Throws the exception of <see cref="Check"/> for <paramref name="id"/>.</summary>
    public static void Throw(int id, int rows, string paramName)
        => throw new ArgumentOutOfRangeException(paramName, id, $"Token id {id} is outside the model's vocabulary of {rows} tokens (valid ids: 0 to {rows - 1}).");
}
