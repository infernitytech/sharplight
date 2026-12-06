using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.TimeSeries;

/// <summary>
/// Rewrites the <c>decode</c> graph of a token forecaster (Chronos: <see cref="Architectures.EncoderDecoderAdapter"/> with cached cross-attention) so
/// that one pass advances many sample paths (lanes), one token per lane, for up to <c>sources</c> encoded contexts at once (#116):
/// <list type="bullet">
/// <item>The self-attention KV caches take the multi-sequence form of <see cref="MultiSequence"/>: CacheWrite gets the
/// <see cref="InputRole.SequenceRows"/> table, CachedAttention the rows and <see cref="InputRole.SequenceRuns"/> tables, both the attribute
/// <c>slots</c>; compile with context length slots · per-lane context (lane s owns cache rows [s · C/S, (s + 1) · C/S)).</item>
/// <item>The cross-attention states (fixed rows, written at <see cref="WellKnown.SourcePastScalar"/>) are shared by every lane and grow to
/// <c>sources</c> · their rows: the first pass of a batch writes the encoder outputs of all its contexts back to back, and each lane's
/// <see cref="InputRole.RowSpans"/> row selects the rows of its own context.</item>
/// </list>
/// Unlike <see cref="MultiSequence.Transform(ComputeGraph, int)"/>, this keeps the plain <c>Attention</c> that reads those shared states.
/// </summary>
internal static class TokenPathBatching
{
    /// <summary>Whether <paramref name="g"/> has the shape this rewrite expects: only CacheWrite, CachedAttention and Attention touch states.</summary>
    public static bool IsSupported(ComputeGraph g)
        => g.Nodes.All(n => !(n.Inputs.Any(v => v.Kind == ValueKind.State) || n.Writes.Length > 0) || n.Op.Name is "CacheWrite" or "CachedAttention" or "Attention")
           && g.TryInput(InputRole.SequenceRows) is null;

    /// <summary>The rewritten graph (see the type's summary).</summary>
    /// <param name="g">The single-path decode graph.</param>
    /// <param name="slots">Lanes per pass (KV cache slots).</param>
    /// <param name="sources">Encoded contexts the shared cross-attention states hold.</param>
    public static ComputeGraph Transform(ComputeGraph g, int slots, int sources)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(slots, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(sources, 1);
        if (!IsSupported(g))
        {
            throw new NotSupportedException($"Graph '{g.Name}' has stateful ops other than CacheWrite, CachedAttention and Attention.");
        }

        var weights = g.Weights.Where(w => w.Weight is not null).ToDictionary(w => w.Name, w => w.Weight!);
        var b = new GraphBuilder(g.Name, n => weights.GetValueOrDefault(n));
        var map = new Dictionary<Value, Value>();
        var states = new Dictionary<StateDefinition, StateDefinition>();
        foreach (var i in g.Inputs)
        {
            map[i] = b.Input(i.Name, i.Input!.Role, i.Type, i.Shape);
        }

        var T = Dim.Sym(WellKnown.TokenSymbol);
        var rows = b.Input(MultiSequence.RowsInput, InputRole.SequenceRows, DataType.I32, new Shape(T, Dim.Of(4)));
        var runs = b.Input("sequence_runs", InputRole.SequenceRuns, DataType.I32, new Shape(Dim.Sym(WellKnown.RunSymbol), Dim.Of(4)));
        foreach (var s in g.RuntimeScalars)
        {
            b.RuntimeScalar(s);
        }

        StateDefinition StateFor(StateDefinition s)
        {
            if (states.TryGetValue(s, out var d))
            {
                return d;
            }

            d = MultiSequence.IsKvState(s) ? s : new StateDefinition
            {
                Name = s.Name, Type = s.Type, Kind = s.Kind, Group = s.Group, Compression = s.Compression, KvScale = s.KvScale,
                Shape = new Shape([Dim.Of(s.Shape[0].Fixed * sources), .. s.Shape.Dims.Skip(1)]),
            };
            return states[s] = d;
        }

        Value Map(Value v)
        {
            if (map.TryGetValue(v, out var m))
            {
                return m;
            }

            m = v.Kind switch
            {
                ValueKind.Weight => b.Weight(v.Name),
                ValueKind.Constant => b.Constant(v.Name, v.Type, v.Shape, v.ConstantData!),
                ValueKind.State => b.State(StateFor(v.State!)),
                _ => throw new InvalidOperationException($"Value {v} has no mapping (not produced before use)."),
            };
            return map[v] = m;
        }

        foreach (var n in g.Nodes)
        {
            var ins = n.Inputs.Select(Map).ToList();
            var attrs = n.Attributes;
            var writes = n.Writes.Select(Map).ToList();
            bool kv = n.Inputs.Concat(n.Writes).Any(v => v.Kind == ValueKind.State && MultiSequence.IsKvState(v.State!));
            switch (n.Op.Name)
            {
                case "CacheWrite" when kv:
                    ins.Add(rows);
                    attrs = attrs.With("slots", (long)slots);
                    break;
                case "CachedAttention":
                    ins.Add(rows);
                    ins.Add(runs);
                    attrs = attrs.With("slots", (long)slots);
                    break;
            }

            IReadOnlyList<Value> outs;
            using (b.Group(n.Group))
            {
                outs = b.Emit(n.Op, ins, attrs, n.Outputs.Length == 1 ? n.Outputs[0].Name : null, writes);
            }

            for (int k = 0; k < outs.Count; k++)
            {
                map[n.Outputs[k]] = outs[k];
            }
        }

        foreach (var (name, v) in g.Outputs)
        {
            b.Output(name, Map(v));
        }

        return b.Build();
    }
}
