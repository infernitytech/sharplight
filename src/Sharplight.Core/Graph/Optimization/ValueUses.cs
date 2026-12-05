namespace Sharplight.Graph.Optimization;

/// <summary>
/// The readers of every value of a graph (nodes reading it as an input, and whether it is a graph output), for the pattern passes
/// that may only absorb a node when nothing else reads its result.
/// </summary>
internal sealed class ValueUses
{
    private readonly Dictionary<Value, List<Node>> _readers = [];
    private readonly HashSet<Value> _outputs;

    public ValueUses(ComputeGraph graph)
    {
        _outputs = [.. graph.Outputs.Values];
        foreach (var n in graph.Nodes)
        {
            foreach (var v in n.Inputs.Concat(n.Writes).Distinct())
            {
                if (!_readers.TryGetValue(v, out var list))
                {
                    _readers[v] = list = [];
                }

                list.Add(n);
            }
        }
    }

    /// <summary>The nodes reading <paramref name="v"/> (each once).</summary>
    public IReadOnlyList<Node> Readers(Value v) => _readers.TryGetValue(v, out var list) ? list : [];

    /// <summary>
    /// The only node reading <paramref name="v"/> (possibly as several of its operands), or <see langword="null"/> when there is none,
    /// several, or <paramref name="v"/> is a graph output.
    /// </summary>
    public Node? SoleReader(Value v) => !_outputs.Contains(v) && _readers.TryGetValue(v, out var list) && list.Count == 1 ? list[0] : null;

    /// <summary>Whether <paramref name="reader"/> is the only node reading <paramref name="v"/> and <paramref name="v"/> is no graph output.</summary>
    public bool OnlyReadBy(Value v, Node reader) => SoleReader(v) == reader;
}
