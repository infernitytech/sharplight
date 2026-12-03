using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Runtime;

/// <summary>
/// Estimates, for a candidate assignment of placement groups to slots, what the segments of each pipeline device hold besides weights and
/// state: the values that cross segments (shared memory as in <see cref="SegmentIoPlan"/>, or buffers per segment), the graph inputs and
/// outputs, and the activation arena. Cheap enough to run for every candidate of <see cref="PlacementPlanner"/>.
/// </summary>
internal sealed class SegmentMemoryEstimator
{
    /// <summary>Fewest rows per pass from which the GPU lowering keeps a decoded panel for codebook products.</summary>
    private const int CodebookPanelMinRows = 9;

    private readonly PlacementOptions _options;
    private readonly int[] _groupOfNode;
    private readonly List<string> _groups = [];
    private readonly bool[] _isExpertGroup;
    /// <summary>Per node, the node whose output it views, or -1: views run where their input was produced.</summary>
    private readonly int[] _viewOf;
    private readonly List<ValueUse> _values = [];
    /// <summary>Per node, scratch that lives while it runs: the decoded f16 panels of prompt-sized codebook products (#519, #635).</summary>
    private readonly long[] _scratch;
    private readonly Dictionary<string, (long Io, long Arena)> _known = [];

    /// <summary>A value of the graph: its bytes at the bounds, producing node (-1: graph input), reading nodes, the last reading node through views.</summary>
    private sealed record ValueUse(long Bytes, int Producer, int[] Readers, int LastUse, bool IsView, bool IsGraphOutput);

    public SegmentMemoryEstimator(ComputeGraph graph, PlacementOptions options, Func<Node, string> groupOf)
    {
        _options = options;
        int count = graph.Nodes.Count;
        _groupOfNode = new int[count];
        _viewOf = new int[count];
        _scratch = new long[count];
        var groupIndex = new Dictionary<string, int>();
        var producer = new Dictionary<Value, int>();
        var readers = new Dictionary<Value, List<int>>();
        Dictionary<Value, long>? panelSets = null;
        for (int i = 0; i < count; i++)
        {
            var n = graph.Nodes[i];
            string group = groupOf(n);
            if (!groupIndex.TryGetValue(group, out int g))
            {
                groupIndex[group] = g = _groups.Count;
                _groups.Add(group);
            }

            _groupOfNode[i] = g;
            _viewOf[i] = n.Op.Category == OpCategory.View && producer.TryGetValue(n.Inputs[0], out int source) ? source : -1;
            if (n.Op.Name == "CodebookMatMul")
            {
                // The products reading the same x keep their panels together (a q / k / v group until its multi-output GEMM, the
                // gate / up pair of the dual GEMM), and the panels take turns in two slots (#635): each counts the panels of all of
                // them and the largest such set (the other slot).
                long k = n.Inputs[0].Shape[-1].Fixed;
                _scratch[i] = PlacementPlanner.ValueBytes(n.Inputs[0], options.Compile) / (4 * k) >= CodebookPanelMinRows
                    ? (panelSets ??= CodebookPanelSets(graph))[n.Inputs[0]] + panelSets.Values.Max() : 0;
            }

            foreach (var v in n.Inputs.Where(v => v.Kind is ValueKind.Input or ValueKind.Intermediate).Distinct())
            {
                if (!readers.TryGetValue(v, out var list))
                {
                    readers[v] = list = [];
                }

                list.Add(i);
            }

            foreach (var o in n.Outputs)
            {
                producer[o] = i;
            }
        }

        _isExpertGroup = [.. _groups.Select(g => g.EndsWith(PlacementPlanner.ExpertGroupSuffix, StringComparison.Ordinal))];
        // Views keep the memory of the value they show alive: last uses, readers before producers.
        var lastUse = new Dictionary<Value, int>();
        for (int i = count - 1; i >= 0; i--)
        {
            var n = graph.Nodes[i];
            foreach (var o in n.Outputs)
            {
                lastUse[o] = Math.Max(lastUse.GetValueOrDefault(o), i);
            }

            int until = n.Op.Category == OpCategory.View ? n.Outputs.Max(o => lastUse[o]) : i;
            foreach (var v in n.Inputs)
            {
                if (v.Kind == ValueKind.Intermediate)
                {
                    lastUse[v] = Math.Max(lastUse.GetValueOrDefault(v), until);
                }
            }
        }

        var graphOutputs = graph.Outputs.Values.ToHashSet();
        foreach (var v in readers.Keys.Concat(producer.Keys).Distinct())
        {
            if (v.Type.Kind == DataTypeKind.String)
            {
                continue;
            }

            int p = producer.GetValueOrDefault(v, -1);
            _values.Add(new ValueUse(PlacementPlanner.ValueBytes(v, options.Compile), p, readers.TryGetValue(v, out var r) ? [.. r] : [], lastUse.GetValueOrDefault(v),
                p >= 0 && graph.Nodes[p].Op.Category == OpCategory.View, graphOutputs.Contains(v)));
        }
    }

    /// <summary>
    /// The largest bytes any pipeline device holds for segment inputs and outputs, and for activations, when the groups run on
    /// <paramref name="groupDevice"/> (groups it does not list: the first device).
    /// </summary>
    /// <param name="groupDevice">The slot of each group.</param>
    /// <param name="streams">Whether the devices also run the routed experts of the fallback (streamed compilations, in the same arena).</param>
    public (long Io, long Arena) Estimate(IReadOnlyDictionary<string, int> groupDevice, bool streams)
    {
        var slotOfGroup = _groups.Select(g => groupDevice.GetValueOrDefault(g)).ToArray();
        string key = string.Join(',', slotOfGroup) + (streams ? "s" : "");
        if (!_known.TryGetValue(key, out var known))
        {
            _known[key] = known = Compute(slotOfGroup, streams);
        }

        return known;
    }

    private (long Io, long Arena) Compute(int[] slotOfGroup, bool streams)
    {
        int count = _groupOfNode.Length;
        var slot = new int[count];
        var run = new int[count];
        for (int i = 0; i < count; i++)
        {
            slot[i] = _viewOf[i] >= 0 ? slot[_viewOf[i]] : slotOfGroup[_groupOfNode[i]];
            run[i] = i == 0 ? 0 : run[i - 1] + (slot[i] == slot[i - 1] ? 0 : 1);
        }

        long io = 0;
        long arena = 0;
        for (int d = 0; d < _options.Devices.Count; d++)
        {
            io = Math.Max(io, IoBytes(d, slot, run));
            arena = Math.Max(arena, ArenaBytes(i => slot[i] == d || (streams && _isExpertGroup[_groupOfNode[i]]), run));
        }

        return (io, arena);
    }

    private long IoBytes(int device, int[] slot, int[] run)
    {
        int copies = SegmentIoPlan.CopiesOn(_options.Devices[device].Device);
        long own = 0;
        var shared = new List<(long Bytes, int First, int Last)>();
        foreach (var v in _values)
        {
            int home = v.Producer < 0 ? -1 : run[v.Producer];
            bool here = v.Producer >= 0 && slot[v.Producer] == device;
            var reading = v.Readers.Where(r => slot[r] == device && run[r] != home).Select(r => run[r]).Distinct().ToList();
            bool crosses = v.IsGraphOutput || v.Readers.Any(r => run[r] != home);
            if (v.Producer < 0 || v.IsGraphOutput || copies == 0)
            {
                own += v.Bytes * (reading.Count + (here && crosses ? 1 : 0));
            }
            else if (here)
            {
                if (crosses)
                {
                    shared.Add((v.Bytes, home, reading.Append(home).Max()));
                }
            }
            else
            {
                shared.AddRange(reading.Select(r => (v.Bytes, r, r)));
            }
        }

        return own + copies * SegmentIoPacker.Pack(shared).Bytes;
    }

    /// <summary>The most bytes of values produced and last read within one run of the nodes <paramref name="on"/> selects that are alive at once.</summary>
    private long ArenaBytes(Func<int, bool> on, int[] run)
    {
        int count = _groupOfNode.Length;
        var change = new long[count + 1];
        foreach (var v in _values)
        {
            if (v.Producer < 0 || v.IsView || v.IsGraphOutput || !on(v.Producer) || v.Readers.Length == 0 || v.Readers.Any(r => run[r] != run[v.Producer]))
            {
                continue;
            }

            change[v.Producer] += v.Bytes;
            change[Math.Min(v.LastUse + 1, count)] -= v.Bytes;
        }

        long alive = 0;
        long most = 0;
        for (int i = 0; i <= count; i++)
        {
            alive += change[i];
            most = Math.Max(most, alive + (i < count && on(i) ? _scratch[i] : 0));
        }

        return most;
    }

    /// <summary>Bytes of the decoded f16 panels of the codebook products reading each x (#519, #635).</summary>
    private static Dictionary<Value, long> CodebookPanelSets(ComputeGraph graph)
        => graph.Nodes.Where(m => m.Op.Name == "CodebookMatMul").GroupBy(m => m.Inputs[0])
            .ToDictionary(g => g.Key, g => g.Sum(m => m.Outputs[0].Shape[-1].Fixed * 2 * m.Inputs[0].Shape[-1].Fixed));
}
