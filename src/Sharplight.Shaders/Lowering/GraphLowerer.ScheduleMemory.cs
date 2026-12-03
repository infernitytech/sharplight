using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// The level order (<see cref="Schedule(List{LoweringUnit})"/>) is dropped for graph order when its estimated activation peak exceeds
    /// graph order's by this factor (and by <see cref="ScheduleMemorySlack"/>).
    /// </summary>
    internal const double ScheduleMemoryRatio = 2.0;

    /// <summary>The least growth of the estimated activation peak (bytes) that drops the level order (see <see cref="ScheduleMemoryRatio"/>).</summary>
    internal const long ScheduleMemorySlack = 256L << 20;

    /// <summary>True when the units are lowered in graph order instead of by dependency level (<see cref="PrefersGraphOrder"/>).</summary>
    private bool _graphOrder;

    /// <summary>
    /// True when <paramref name="levelOrder"/> (the units of <paramref name="graphOrder"/> sorted by dependency level) would hold far more
    /// activations at once than graph order (#1273). Sorting by level hoists every unit to the earliest level its inputs allow, so the
    /// independent branches of a graph all run their first steps before any finishes: DiNAT's neighborhood attention, gathered in chunks of
    /// queries that each fit 128 MiB, gathered the keys and values of all ~20 chunks of a layer at one level (18 GB at 640 px on Metal,
    /// against under 1 GiB in graph order). Launches of one level share a batch, so graph order costs concurrency; it is taken only when
    /// the level order's peak is above <see cref="ScheduleMemoryRatio"/> times graph order's and <see cref="ScheduleMemorySlack"/> more.
    /// </summary>
    private bool PrefersGraphOrder(List<LoweringUnit> graphOrder, List<LoweringUnit> levelOrder)
    {
        long graphPeak = EstimatePeakActivations(graphOrder);
        long levelPeak = EstimatePeakActivations(levelOrder);
        return levelPeak > graphPeak * ScheduleMemoryRatio && levelPeak - graphPeak > ScheduleMemorySlack;
    }

    /// <summary>
    /// The largest sum of live activation bytes when <paramref name="units"/> run in this order: an intermediate read by another unit lives
    /// from its producer to its last reader (views share their input's bytes; segment outputs, weights, inputs and states are not counted).
    /// An estimate for comparing orders: fused groups' internal values, scratch and the level-deferred reuse of the allocator are ignored.
    /// </summary>
    private long EstimatePeakActivations(List<LoweringUnit> units)
    {
        var root = new Dictionary<Value, Value>();
        var producer = new Dictionary<Value, int>();
        var lastUse = new Dictionary<Value, int>();
        for (int u = 0; u < units.Count; u++)
        {
            foreach (var n in units[u].Nodes)
            {
                foreach (var i in n.Inputs)
                {
                    if (root.TryGetValue(i, out var r) && producer[r] != u)
                    {
                        lastUse[r] = u;
                    }
                }

                foreach (var o in n.Outputs)
                {
                    var r = units[u].IsView && root.TryGetValue(n.Inputs[0], out var source) ? source : o;
                    root[o] = r;
                    producer.TryAdd(r, u);
                }
            }
        }

        var freeAt = new Dictionary<int, List<Value>>();
        foreach (var (r, u) in lastUse)
        {
            if (r.Kind != ValueKind.Intermediate || _segmentOutputs.Contains(r))
            {
                continue;
            }

            if (!freeAt.TryGetValue(u, out var list))
            {
                freeAt[u] = list = [];
            }

            list.Add(r);
        }

        long live = 0;
        long peak = 0;
        var sizes = new Dictionary<Value, long>();
        for (int u = 0; u < units.Count; u++)
        {
            foreach (var n in units[u].Nodes)
            {
                foreach (var o in n.Outputs)
                {
                    if (root[o] == o && lastUse.ContainsKey(o) && o.Kind == ValueKind.Intermediate && !_segmentOutputs.Contains(o))
                    {
                        long bytes = o.Type.ByteSize(BoundShape(o.Shape).Aggregate(1L, (a, b) => a * b));
                        sizes[o] = bytes;
                        live += bytes;
                    }
                }
            }

            peak = Math.Max(peak, live);
            if (freeAt.TryGetValue(u, out var dead))
            {
                foreach (var r in dead)
                {
                    live -= sizes.GetValueOrDefault(r);
                }
            }
        }

        return peak;
    }
}
