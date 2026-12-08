using Sharplight.Models;

namespace Sharplight.Import.Diffusers;

/// <summary>
/// Maps the tensors of a MiniMax H3 transformer in the original names (the single files of ComfyUI and their GGUF conversions; the
/// model's state-dict layout: fused query / key / value projections with all queries first, the feed-forward's gate half before its
/// value half) to the canonical vocabulary of <c>MiniMaxH3TransformerGraphBuilder</c>.
/// </summary>
internal static class MiniMaxH3Names
{
    /// <summary>The canonical weight prefix of the transformer.</summary>
    public const string TransformerPrefix = "transformer.";

    /// <summary>Adds one tensor.</summary>
    /// <param name="name">The original name without a file prefix.</param>
    /// <param name="weight">The tensor.</param>
    /// <param name="weights">The canonical weights.</param>
    public static void Add(string name, WeightInfo weight, CanonicalWeights weights)
    {
        if (name == "rope.inv_freq")
        {
            // A function of the rotary base and frequency count; the graph computes it.
            return;
        }

        if (name == "adaln_t_table")
        {
            // [grid, T] → [T, grid]: the graph multiplies the interpolation weights of the grid points with it.
            weights.Add(TransformerPrefix + name, WeightTransforms.Transpose2D(weight, TransformerPrefix + name));
            return;
        }

        weights.Add(TransformerPrefix + name, weight);
    }
}
