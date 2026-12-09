using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// What a task client's footprint counts for one of its graphs (#2512): the graph's estimate with its split partial buffers in place of the pool
/// granule, which the footprint counts once.
/// </summary>
internal static class GraphFootprintParts
{
    /// <summary>The graph's estimate without the granule, with its split partials (all of it: weights, state, activations).</summary>
    public static long Total(TaskModel model, string role, string graph)
    {
        var estimate = model.EstimateComponent(role, graph);
        return estimate.Total - estimate.ActivationBytes + Activations(model, role, graph);
    }

    /// <summary>The graph's activations without the granule, with its split partials.</summary>
    public static long Activations(TaskModel model, string role, string graph)
    {
        var resolved = model.ResolveComponent(role, graph, null);
        return model.EstimateComponent(role, graph).ActivationBytes - PlacementPlanner.GranuleBytes
            + PlacementPlanner.SplitPartialBytes(resolved, model.EstimateOptions(role, resolved));
    }
}
