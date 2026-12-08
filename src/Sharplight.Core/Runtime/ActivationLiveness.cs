using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Runtime;

/// <summary>
/// The most bytes of a graph's intermediate values alive at once in the order a GPU lowering runs its nodes (#1153, #2468): what the
/// lowering's activation arena packs by liveness (<c>ActivationAllocator</c>), without lowering a kernel. A value lives from its producer
/// to its last reader; a view (reshape, slice, ...) shows its source's bytes, so it keeps the source alive instead of taking bytes of its
/// own. Graph inputs and outputs have buffers of their own and are not counted.
/// <para>
/// The lowering sorts its nodes by dependency level (<c>GraphLowerer.Schedule</c>: a node runs at the earliest level its inputs allow,
/// stable in graph order within a level) so that independent launches share batches. That hoists every node whose inputs are ready early:
/// Swin's relative-position-bias gathers (they read only weights) all run at the first levels and stay alive until their block, and
/// independent branches start together. On OneFormer swin-large at 384² that is 370 MiB live against 267 MiB in graph order, and the
/// CUDA arena was 1.47 times the former but 2.04 times the latter (#2468). The level order is the one counted, unless the lowering
/// itself drops it for graph order (<see cref="LevelOrderRatio"/>); never below graph order's peak (the lowering's fused units run
/// in a slightly different level order than single nodes).
/// </para>
/// </summary>
internal static class ActivationLiveness
{
    /// <summary>
    /// The lowering keeps graph order when the level order's peak exceeds graph order's by this factor and by
    /// <see cref="LevelOrderSlack"/> (<c>GraphLowerer.ScheduleMemoryRatio</c>, #1273).
    /// </summary>
    internal const double LevelOrderRatio = 2.0;

    /// <summary>The least growth of the peak that makes the lowering keep graph order (<c>GraphLowerer.ScheduleMemorySlack</c>).</summary>
    internal const long LevelOrderSlack = 256L << 20;

    /// <summary>The peak live bytes of <paramref name="graph"/>'s intermediate values with the symbols bound by <paramref name="options"/>.</summary>
    public static long PeakBytes(ComputeGraph graph, CompileOptions options)
    {
        int count = graph.Nodes.Count;
        var graphOrder = new int[count];
        for (int i = 0; i < count; i++)
        {
            graphOrder[i] = i;
        }

        long graphPeak = PeakBytes(graph, options, graphOrder);
        long levelPeak = PeakBytes(graph, options, LevelOrder(graph));
        if (levelPeak > graphPeak * LevelOrderRatio && levelPeak - graphPeak > LevelOrderSlack)
        {
            return graphPeak;
        }

        return Math.Max(graphPeak, levelPeak);
    }

    /// <summary>
    /// The node indices of <paramref name="graph"/> sorted by dependency level as the lowering schedules them: a node's level is the
    /// latest finish of its inputs' producers and of the previous node touching the same state; a view finishes at its own level, every
    /// other node one level later. Stable in graph order within a level.
    /// </summary>
    internal static int[] LevelOrder(ComputeGraph graph)
    {
        var nodes = graph.Nodes;
        int count = nodes.Count;
        var producer = new Dictionary<Value, int>();
        var lastState = new Dictionary<StateDefinition, int>();
        var level = new int[count];
        var finish = new int[count];
        var states = new List<StateDefinition>();
        for (int i = 0; i < count; i++)
        {
            var n = nodes[i];
            int lv = 0;
            states.Clear();
            foreach (var v in n.Inputs.Concat(n.Writes))
            {
                if (producer.TryGetValue(v, out int p))
                {
                    lv = Math.Max(lv, finish[p]);
                }

                if (v.Kind == ValueKind.State && v.State is { } st)
                {
                    if (lastState.TryGetValue(st, out int q))
                    {
                        lv = Math.Max(lv, finish[q]);
                    }

                    states.Add(st);
                }
            }

            foreach (var st in states)
            {
                lastState[st] = i;
            }

            level[i] = lv;
            finish[i] = lv + (n.Op.Category == OpCategory.View ? 0 : 1);
            foreach (var o in n.Outputs)
            {
                producer[o] = i;
            }
        }

        var order = new int[count];
        for (int i = 0; i < count; i++)
        {
            order[i] = i;
        }

        // Array.Sort is not stable: the graph index breaks ties.
        Array.Sort(order, (a, b) => level[a] != level[b] ? level[a].CompareTo(level[b]) : a.CompareTo(b));
        return order;
    }

    /// <summary>The peak live bytes when the nodes run in <paramref name="order"/> (node indices, a topological order).</summary>
    private static long PeakBytes(ComputeGraph graph, CompileOptions options, int[] order)
    {
        int count = order.Length;
        var nodes = graph.Nodes;
        var producer = new Dictionary<Value, int>();
        for (int k = 0; k < count; k++)
        {
            foreach (var o in nodes[order[k]].Outputs)
            {
                producer[o] = k;
            }
        }

        // Last uses (positions in the order) through views, readers before producers.
        var lastUse = new Dictionary<Value, int>();
        for (int k = count - 1; k >= 0; k--)
        {
            var n = nodes[order[k]];
            int until = k;
            if (n.Op.Category == OpCategory.View)
            {
                foreach (var o in n.Outputs)
                {
                    until = Math.Max(until, lastUse.GetValueOrDefault(o, k));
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
            if (nodes[order[p]].Op.Category == OpCategory.View || graphOutputs.Contains(v) || v.Kind != ValueKind.Intermediate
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
        for (int k = 0; k < count; k++)
        {
            alive += change[k];
            most = Math.Max(most, alive);
        }

        return most;
    }
}
