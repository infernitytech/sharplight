using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// What a task client's footprint counts for the graphs it keeps (#2512): each graph's estimate with its split partial buffers in place of the
/// pool granule, and the granule once in place of the largest graph's split partials.
/// </summary>
internal static class GraphFootprintParts
{
    /// <summary>The footprint of <paramref name="graphs"/> held together (weights summed: the graphs must not share weights).</summary>
    public static long Total(TaskModel model, params (string Role, string Graph)[] graphs)
        => graphs.Sum(g => model.EstimateComponent(g.Role, g.Graph).Total) - Saved(model, graphs);

    /// <summary>The activations of <paramref name="graphs"/> held together.</summary>
    public static long ActivationBytes(TaskModel model, params (string Role, string Graph)[] graphs)
        => graphs.Sum(g => model.EstimateComponent(g.Role, g.Graph).ActivationBytes) - Saved(model, graphs);

    /// <summary>The granules of all graphs but one, less the split partials of all graphs but the largest.</summary>
    private static long Saved(TaskModel model, (string Role, string Graph)[] graphs)
    {
        var splits = graphs.Select(g =>
        {
            var resolved = model.ResolveComponent(g.Role, g.Graph, null);
            return PlacementPlanner.SplitPartialBytes(resolved, model.EstimateOptions(g.Role, resolved));
        }).ToList();
        return (graphs.Length - 1) * PlacementPlanner.GranuleBytes - (splits.Sum() - splits.Max());
    }
}
