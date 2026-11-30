using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

public sealed partial class GraphLowerer
{
    /// <summary>
    /// Concatenation outputs that reuse an earlier concatenation's buffer (<see cref="PlanSharedConcatBuffers"/>) → (that concatenation's
    /// output, the input both read in place from its slice of the buffer).
    /// </summary>
    private readonly Dictionary<Value, (Value Owner, Value Shared)> _sharedConcatBuffers = [];

    /// <summary>
    /// Lets concatenations that repeat another concatenation's in-place input reuse its buffer, so that input is written once instead
    /// of being copied into every one of them (#565: RAFT's update block concatenates the shared context <c>inp</c> with each refinement
    /// step's motion features and flow, 12 times; <see cref="PlanConcatSlices(List{LoweringUnit})"/> gives a value one slice, so 11 of
    /// them copied it). A concatenation C joins the buffer of the concatenation O that <c>s</c> is computed in when C reads <c>s</c> once
    /// at the same byte offset of an output of O's type, axis and bound shape, neither is a segment output, nested, channels-last or read
    /// as parts, and C has no permuted input. The members of one buffer must follow each other: every launch writing C (its slice
    /// producers and its own copies) is lowered after every launch reading the previous member, so the hazard tracker orders the
    /// overwrite after those reads (write after read), and direct readers of <c>s</c> read bytes no member writes. Each member stays a
    /// root of its own (derived copies, staged conv inputs and quantized activations are keyed by root and must not be served across
    /// members); only O allocates, and it lives until the last member's last use. Off with
    /// <c>SHARPLIGHT_NO_SHARED_CONCAT_BUFFERS=1</c>.
    /// </summary>
    private void PlanSharedConcatBuffers(List<LoweringUnit> units)
    {
        if (!DiagnosticSwitches.ConcatInPlace || !DiagnosticSwitches.SharedConcatBuffers || _concatSlices.Count == 0)
        {
            return;
        }

        var unitOf = new Dictionary<Node, int>();
        var concats = new Dictionary<Value, Node>();
        for (int u = 0; u < units.Count; u++)
        {
            foreach (var node in units[u].Nodes)
            {
                unitOf[node] = u;
                if (node.Op.Name == "Concat")
                {
                    concats[node.Output] = node;
                }
            }
        }

        var chains = new Dictionary<Value, List<(Node Concat, Value Shared)>>();
        foreach (var (concat, _) in concats.Values.Select(c => (c, unitOf[c])).OrderBy(e => e.Item2))
        {
            foreach (var input in concat.Inputs.Distinct())
            {
                if (_concatSlices.TryGetValue(input, out var slice) && slice.Concat != concat.Output && slice.Strides is null
                    && !_denseConcatSlices.Contains(input) && concats.TryGetValue(slice.Concat, out var owner)
                    && SharesSlice(owner, concat, input))
                {
                    if (!chains.TryGetValue(owner.Output, out var chain))
                    {
                        chains[owner.Output] = chain = [];
                    }

                    chain.Add((concat, input));
                    break;
                }
            }
        }

        foreach (var (ownerOutput, members) in chains)
        {
            var owner = concats[ownerOutput];
            var tail = ownerOutput;
            foreach (var (concat, shared) in members)
            {
                var y = concat.Output;
                if (members.Any(m => m.Shared != shared) || LastRead(units, tail, shared, tail == ownerOutput) >= FirstWrite(units, y))
                {
                    continue;
                }

                _sharedConcatBuffers[y] = (ownerOutput, shared);
                _concatSliceRoots.Add(y);
                if (_lastUse.TryGetValue(y, out int last))
                {
                    _lastUse[ownerOutput] = Math.Max(_lastUse.GetValueOrDefault(ownerOutput), last);
                }

                tail = y;
            }
        }
    }

    /// <summary>
    /// True when <paramref name="member"/> may reuse the buffer of <paramref name="owner"/>, in whose slice <paramref name="shared"/> is
    /// computed: same output type, axis and bound shape, <paramref name="shared"/> read once at the same slice, both outputs plain
    /// (no segment output, not nested in another slice, not channels-last nor read as conv parts) and no permuted input in
    /// <paramref name="member"/>.
    /// </summary>
    private bool SharesSlice(Node owner, Node member, Value shared)
    {
        var y = member.Output;
        var o = owner.Output;
        int axis = Axis(member);
        if (Axis(owner) != axis || y.Type != o.Type || !BoundShape(y.Shape).SequenceEqual(BoundShape(o.Shape))
            || member.Inputs.Count(i => i == shared) != 1 || owner.Inputs.Count(i => i == shared) != 1
            || member.Inputs.Any(_permutedSliceInputs.ContainsKey) || owner.Inputs.Any(_permutedSliceInputs.ContainsKey))
        {
            return false;
        }

        foreach (var v in new[] { y, o })
        {
            if (_segmentOutputs.Contains(v) || _concatSlices.ContainsKey(v) || _channelsLastConcats.ContainsKey(v) || _channelsLastParts.ContainsKey(v)
                || _convConcats.ContainsKey(v) || _channelsLastSources.Any(s => RootOf(s) == v) || _sharedConcatBuffers.ContainsKey(v))
            {
                return false;
            }
        }

        return SliceStart(owner, shared, axis) == SliceStart(member, shared, axis);
    }

    private static int Axis(Node concat)
    {
        int axis = concat.Attributes.Get<int>("axis");
        return axis < 0 ? axis + concat.Output.Rank : axis;
    }

    /// <summary>Index along the concatenation axis at which <paramref name="input"/>'s slice of <paramref name="concat"/> starts.</summary>
    private long SliceStart(Node concat, Value input, int axis)
    {
        long start = 0;
        foreach (var i in concat.Inputs)
        {
            if (i == input)
            {
                return start;
            }

            start += Bound(i.Shape.Dims[axis]);
        }

        return -1;
    }

    /// <summary>
    /// Index of the last unit reading the buffer of <paramref name="root"/>: nodes reading a value rooted there (but for
    /// <paramref name="shared"/> itself, whose bytes no member writes), and the conv readers of a concatenation read as parts. For a member
    /// (<paramref name="owner"/> false) the planned last use, which includes the extensions of channels-last and conv part readers, counts too.
    /// </summary>
    private int LastRead(List<LoweringUnit> units, Value root, Value shared, bool owner)
    {
        int last = owner ? -1 : _lastUse.GetValueOrDefault(root, -1);
        var parted = _convConcats.Where(c => RootOf(c.Value.First) == root || RootOf(c.Value.Second) == root).Select(c => c.Key).ToHashSet();
        for (int u = 0; u < units.Count; u++)
        {
            foreach (var node in units[u].Nodes)
            {
                if (node.Inputs.Any(i => (i != shared && RootOf(i) == root) || parted.Contains(RootOf(i))))
                {
                    last = Math.Max(last, u);
                }
            }
        }

        return last;
    }

    /// <summary>Index of the first unit writing the buffer of <paramref name="root"/>: producers of any value rooted there (slices included).</summary>
    private int FirstWrite(List<LoweringUnit> units, Value root)
    {
        for (int u = 0; u < units.Count; u++)
        {
            if (units[u].Nodes.Any(n => n.Outputs.Any(o => RootOf(o) == root)))
            {
                return u;
            }
        }

        return int.MaxValue;
    }
}
