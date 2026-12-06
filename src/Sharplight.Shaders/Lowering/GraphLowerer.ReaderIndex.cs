using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Shaders.Lowering;

// The segment's readers by root (#1952): questions about "every node reading this value" answered from an index instead of a scan of the
// whole segment per question, which made lowering quadratic in the nodes (ESMFold's 48-block trunk: ~8,000 nodes, seconds per length).
internal sealed partial class GraphLowerer
{
    /// <summary>Root → the inputs of segment nodes whose root it is, in segment order (node, then input); see <see cref="ReadersOfRoot"/>.</summary>
    private Dictionary<Value, List<NodeInput>>? _readersByRoot;

    /// <summary>The <see cref="_rootVersion"/> <see cref="_readersByRoot"/> was built at.</summary>
    private int _readersVersion = -1;

    /// <summary>Changes whenever <see cref="_root"/> does (the reader index follows it).</summary>
    private int _rootVersion;

    /// <summary>Segment node → its position in <see cref="GraphSegment.Nodes"/>.</summary>
    private Dictionary<Node, int>? _nodePositions;

    /// <summary>
    /// Every input of a segment node whose root (<see cref="RootOf"/>, as of now) is <paramref name="root"/>, in the order a scan of
    /// <see cref="GraphSegment.Nodes"/> and their inputs meets them; empty when none. A value that is not a root has no readers here.
    /// </summary>
    private IReadOnlyList<NodeInput> ReadersOfRoot(Value root)
    {
        if (_readersByRoot is null || _readersVersion != _rootVersion)
        {
            var index = new Dictionary<Value, List<NodeInput>>();
            var nodes = _seg.Nodes;
            for (int position = 0; position < nodes.Count; position++)
            {
                var node = nodes[position];
                for (int i = 0; i < node.Inputs.Length; i++)
                {
                    var r = RootOf(node.Inputs[i]);
                    if (!index.TryGetValue(r, out var list))
                    {
                        index[r] = list = [];
                    }

                    list.Add(new NodeInput(node, i, position));
                }
            }

            _readersByRoot = index;
            _readersVersion = _rootVersion;
        }

        return _readersByRoot.TryGetValue(root, out var readers) ? readers : [];
    }

    /// <summary>Orders node inputs as a scan of the segment meets them: by node position, then input.</summary>
    private static readonly Comparer<NodeInput> s_segmentOrder
        = Comparer<NodeInput>.Create((a, b) => a.Position != b.Position ? a.Position.CompareTo(b.Position) : a.Input.CompareTo(b.Input));

    /// <summary>
    /// Adds to <paramref name="inputs"/> the node inputs that are <paramref name="value"/> itself (not merely of its root) and come after
    /// <paramref name="after"/> in segment order (all of them when null).
    /// </summary>
    private void AddReadersOf(SortedSet<NodeInput> inputs, Value value, NodeInput? after)
    {
        foreach (var r in ReadersOfRoot(RootOf(value)))
        {
            if (r.Node.Inputs[r.Input] == value && (after is not { } first || s_segmentOrder.Compare(r, first) > 0))
            {
                inputs.Add(r);
            }
        }
    }

    /// <summary>The position of segment node <paramref name="node"/> in <see cref="GraphSegment.Nodes"/>.</summary>
    private int NodePosition(Node node)
    {
        if (_nodePositions is null)
        {
            _nodePositions = new Dictionary<Node, int>(_seg.Nodes.Count);
            for (int i = 0; i < _seg.Nodes.Count; i++)
            {
                _nodePositions.TryAdd(_seg.Nodes[i], i);
            }
        }

        return _nodePositions[node];
    }

    /// <summary>Input <see cref="Input"/> of segment node <see cref="Node"/>, the <see cref="Position"/>-th node of the segment.</summary>
    private readonly record struct NodeInput(Node Node, int Input, int Position);
}
