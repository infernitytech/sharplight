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
    public static long PeakBytes(ComputeGraph graph, CompileOptions options) => Peaks(graph, options).Live;

    /// <summary>
    /// The peak live bytes of <paramref name="graph"/>'s intermediate values (<see cref="PeakBytes(ComputeGraph, CompileOptions)"/>) and the peak of
    /// the values alive at a node plus the scratch the lowering allocates for that node alone (<see cref="NodeScratchBytes"/>), in the same order.
    /// </summary>
    /// <param name="graph">The graph.</param>
    /// <param name="options">The symbol bounds.</param>
    public static (long Live, long WithScratch) Peaks(ComputeGraph graph, CompileOptions options)
    {
        int count = graph.Nodes.Count;
        var graphOrder = new int[count];
        for (int i = 0; i < count; i++)
        {
            graphOrder[i] = i;
        }

        var graphPeak = PeakBytes(graph, options, graphOrder, null);
        var levelPeak = PeakBytes(graph, options, LevelOrder(graph, out int[] levels), levels);
        if (levelPeak.Live > graphPeak.Live * LevelOrderRatio && levelPeak.Live - graphPeak.Live > LevelOrderSlack)
        {
            return graphPeak;
        }

        return (Math.Max(graphPeak.Live, levelPeak.Live), Math.Max(graphPeak.WithScratch, levelPeak.WithScratch));
    }

    /// <summary>
    /// Bytes of scratch the GPU lowering allocates in the arena for <paramref name="n"/> alone, next to the values alive while it runs (#2469):
    /// the im2col matrix of a dense Conv1d over a constant kernel that runs as im2col + GEMM (<c>GraphLowerer.LowerConv1dGemm</c>), f32
    /// [T_out, C·K]. Kokoro's acoustic decoder at 3,000 frames holds a 1,933 MiB one next to 1,582 MiB of live values: its CUDA arena was 3,680 MiB
    /// against a live peak of 1,757 MiB, 2.1 times, where 1.5 times covers the scratch of LLM and segmenter graphs (<see cref="PlacementPlanner.EstimateArena"/>).
    /// The conditions are the lowering's (<c>GraphLowerer.Conv1dGemmRows</c>: a product of at least 32 outputs, a reduction of at least 64 that is
    /// a multiple of 32, and from 2^16 weight elements 1 row, from 2^13 2 rows, otherwise 16 rows); its weight-type check is left out.
    /// </summary>
    /// <param name="n">The node.</param>
    /// <param name="options">The symbol bounds.</param>
    internal static long NodeScratchBytes(Node n, CompileOptions options)
    {
        if (n.Op.Name != "Conv1d" || n.Inputs.Length < 2 || n.Attributes.Get("groups", 1L) != 1 || n.Inputs[1].Kind is not (ValueKind.Weight or ValueKind.Constant)
            || n.Inputs[1].Shape is not { Rank: 3 } w || w.Dims.Any(d => d.IsSymbolic) || n.Outputs.Length == 0 || n.Outputs[0].Shape is not { Rank: 2 } y)
        {
            return 0;
        }

        long outputs = w[0].Fixed;
        long reduction = w[1].Fixed * w[2].Fixed;
        long product = outputs * reduction;
        if (outputs < Conv1dGemmMinOutputs || reduction < Conv1dGemmMinReduction || reduction % Conv1dGemmReductionStep != 0)
        {
            return 0;
        }

        long rows = y[0].IsSymbolic ? Math.Max(1, options.HasBound(y[0].Symbol!) ? options.Bound(y[0].Symbol!) : options.MaxTokens) : y[0].Fixed;
        long first = product >= 1L << 16 ? 1 : product >= 1L << 13 ? 2 : 16;
        return rows >= first ? DataType.F32.ByteSize(rows * reduction) : 0;
    }

    /// <summary>
    /// The arena bytes per byte of values alive next to a node's scratch (<see cref="NodeScratchBytes"/>), in tenths: the scratch matrix is one
    /// block larger than any hole between the values, so it lies above them, and first fit leaves the values spread over more than their
    /// bytes. RTX 4090 CUDA profile (#2512): Qwen3-TTS's codec decoder (325 frames) placed a 1,599 MiB im2col matrix above 686 MiB of values
    /// spread over 1,071 MiB (1.56 times; arena 2,671 MiB against 2,285 counted with the values once), Kokoro's acoustic decoder a 1,933 MiB one
    /// above 1,407 MiB of values over 1,630 (1.16 times).
    /// </summary>
    private const long ScratchValueTenths = 17;

    /// <summary>The fewest outputs of a Conv1d the lowering runs as im2col + GEMM (<see cref="NodeScratchBytes"/>).</summary>
    private const long Conv1dGemmMinOutputs = 32;

    /// <summary>The smallest reduction (channels · taps) of a Conv1d the lowering runs as im2col + GEMM (<see cref="NodeScratchBytes"/>).</summary>
    private const long Conv1dGemmMinReduction = 64;

    /// <summary>The reduction of a Conv1d the lowering runs as im2col + GEMM is a multiple of this (<see cref="NodeScratchBytes"/>).</summary>
    private const long Conv1dGemmReductionStep = 32;

    /// <summary>
    /// The node indices of <paramref name="graph"/> sorted by dependency level as the lowering schedules them: a node's level is the
    /// latest finish of its inputs' producers and of the previous node touching the same state; a view finishes at its own level, every
    /// other node one level later. Stable in graph order within a level.
    /// </summary>
    internal static int[] LevelOrder(ComputeGraph graph) => LevelOrder(graph, out _);

    /// <summary><see cref="LevelOrder(ComputeGraph)"/>, with the level of every node (by node index).</summary>
    private static int[] LevelOrder(ComputeGraph graph, out int[] level)
    {
        var nodes = graph.Nodes;
        int count = nodes.Count;
        var producer = new Dictionary<Value, int>();
        var lastState = new Dictionary<StateDefinition, int>();
        level = new int[count];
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
        var levels = level;
        Array.Sort(order, (a, b) => levels[a] != levels[b] ? levels[a].CompareTo(levels[b]) : a.CompareTo(b));
        return order;
    }

    /// <summary>
    /// The peak live bytes when the nodes run in <paramref name="order"/> (node indices, a topological order), and the peak of those bytes plus
    /// the running node's scratch (<see cref="NodeScratchBytes"/>). With <paramref name="levels"/> (the order is the level order) the latter
    /// frees a value as the lowering does: when its last reader's dependency level is over (<c>GraphLowerer.FreeDeadValues</c>), so the values
    /// whose last reader runs at a node's level are still alive next to its scratch.
    /// </summary>
    private static (long Live, long WithScratch) PeakBytes(ComputeGraph graph, CompileOptions options, int[] order, int[]? levels)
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

        // The position after the last node of each position's level (levels known), else the next position.
        var levelEnd = new int[count];
        for (int k = count - 1; k >= 0; k--)
        {
            levelEnd[k] = levels is not null && k + 1 < count && levels[order[k + 1]] == levels[order[k]] ? levelEnd[k + 1] : k + 1;
        }

        var graphOutputs = graph.Outputs.Values.ToHashSet();
        var change = new long[count + 1];
        var held = new long[count + 1];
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
            held[p] += bytes;
            held[levelEnd[Math.Min(last, count - 1)]] -= bytes;
        }

        long alive = 0;
        long kept = 0;
        long most = 0;
        long withScratch = 0;
        for (int k = 0; k < count; k++)
        {
            alive += change[k];
            kept += held[k];
            most = Math.Max(most, alive);

            // A scratch matrix larger than any hole between the values goes above them, and first fit spreads the values over more
            // than their bytes (ScratchValueTenths, #2512).
            long scratch = NodeScratchBytes(nodes[order[k]], options);
            withScratch = Math.Max(withScratch, scratch > 0 ? kept * ScratchValueTenths / 10 + scratch : kept);
        }

        return (most, withScratch);
    }
}
