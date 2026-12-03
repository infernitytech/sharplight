using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Runtime;

/// <summary>
/// The most bytes of a graph's intermediate values alive at once when its nodes run in graph order (#1153): what the GPU lowering's
/// activation arena packs by liveness (<c>ActivationAllocator</c>), without lowering a kernel. A value lives from its producer to its last
/// reader; a view (reshape, slice, ...) shows its source's bytes, so it keeps the source alive instead of taking bytes of its own.
/// Graph inputs and outputs have buffers of their own and are not counted.
/// </summary>
internal static class ActivationLiveness
{
    /// <summary>The peak live bytes of <paramref name="graph"/>'s intermediate values with the symbols bound by <paramref name="options"/>.</summary>
    public static long PeakBytes(ComputeGraph graph, CompileOptions options)
    {
        int count = graph.Nodes.Count;
        var producer = new Dictionary<Value, int>();
        for (int i = 0; i < count; i++)
        {
            foreach (var o in graph.Nodes[i].Outputs)
            {
                producer[o] = i;
            }
        }

        // Last uses through views, readers before producers.
        var lastUse = new Dictionary<Value, int>();
        for (int i = count - 1; i >= 0; i--)
        {
            var n = graph.Nodes[i];
            int until = i;
            if (n.Op.Category == OpCategory.View)
            {
                foreach (var o in n.Outputs)
                {
                    until = Math.Max(until, lastUse.GetValueOrDefault(o, i));
                }
            }

            foreach (var v in n.Inputs)
            {
                if (v.Kind == ValueKind.Intermediate)
                {
                    lastUse[v] = Math.Max(lastUse.GetValueOrDefault(v), until);
                }
            }
        }

        var graphOutputs = graph.Outputs.Values.ToHashSet();
        var change = new long[count + 1];
        foreach (var (v, p) in producer)
        {
            if (graph.Nodes[p].Op.Category == OpCategory.View || graphOutputs.Contains(v) || v.Kind != ValueKind.Intermediate
                || v.Type.Kind == DataTypeKind.String)
            {
                continue;
            }

            // An output nobody reads (a node's second result) still takes its bytes while the node runs.
            int last = lastUse.GetValueOrDefault(v, p);
            long bytes = PlacementPlanner.ValueBytes(v, options);
            change[p] += bytes;
            change[Math.Min(last + 1, count)] -= bytes;
        }

        long alive = 0;
        long most = 0;
        for (int i = 0; i < count; i++)
        {
            alive += change[i];
            most = Math.Max(most, alive);
        }

        return most;
    }
}
