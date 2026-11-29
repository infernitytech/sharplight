using Sharplight.Graph;

namespace Sharplight.Cpu;

// Channel concats written in place (#291): the producers of a channels-last channel Concat's inputs write straight into
// their channel range of the concat's output buffer, so the Concat step copies only the inputs that are not there yet.
internal sealed unsafe partial class CpuCompiledSegment
{
    /// <summary>Values whose producer may write them into a channel range of a channel Concat's output (planned before lowering).</summary>
    private readonly Dictionary<Value, (Node Concat, long Channel)> _concatSlots = [];

    /// <summary>Channels-last outputs of the planned concats, made when the first producer writes into one.</summary>
    private readonly Dictionary<Node, TRef> _concatOutputs = [];

    /// <summary>
    /// Plans which values can be written into the output of the channel Concat that reads them. A candidate is a value a
    /// rank-4 f32 Concat along the channels reads once, that is produced in this segment, is not a segment output and not
    /// itself a Concat output; or the source of channel Slices (a Split) that the Concat reads in their order at a
    /// consistent offset, covering the source's channels exactly. Each value takes at most one concat. Whether the
    /// producer then writes in place is decided when it is lowered (<see cref="PlaceInConcat"/>).
    /// </summary>
    private void PlanConcatsInPlace()
    {
        if (!ChannelsLastEnabled || DiagnosticSwitches.NoConcatInPlace)
        {
            return;
        }

        foreach (var n in _segment.Nodes)
        {
            if (n.Op.Name != "Concat" || n.Inputs.Length < 2 || !ChannelConcatShapes(n))
            {
                continue;
            }

            var offsets = new long[n.Inputs.Length];
            long total = 0;
            for (int i = 0; i < offsets.Length; i++)
            {
                offsets[i] = total;
                total += n.Inputs[i].Shape[1].Fixed;
            }

            for (int i = 0; i < offsets.Length; i++)
            {
                var x = n.Inputs[i];
                if (x.Producer is { Op.Name: "Slice" } slice && ChannelSlice(slice) is { } start)
                {
                    var source = slice.Inputs[0];
                    long baseChannel = offsets[i] - start;
                    if (!_concatSlots.ContainsKey(source) && SliceSourceFits(n, offsets, source, baseChannel) && CanWriteInPlace(source, n))
                    {
                        _concatSlots[source] = (n, baseChannel);
                    }
                }
                else if (n.Inputs.Count(v => v == x) == 1 && !_concatSlots.ContainsKey(x) && CanWriteInPlace(x, n))
                {
                    _concatSlots[x] = (n, offsets[i]);
                }
            }
        }
    }

    /// <summary>True for a rank-4 f32 Concat along axis 1 whose inputs have its batch and fixed channels, height and width.</summary>
    private static bool ChannelConcatShapes(Node n)
    {
        var y = n.Output.Shape;
        if (y.Rank != 4 || n.Output.Type != Tensors.DataType.F32 || NormalizeAxis(n.Attributes.Get<int>("axis"), 4) != 1)
        {
            return false;
        }

        foreach (var x in n.Inputs)
        {
            var s = x.Shape;
            if (s.Rank != 4 || x.Type != Tensors.DataType.F32 || !s[0].Equals(y[0]) || s[1].IsSymbolic || !s[2].Equals(y[2]) || !s[3].Equals(y[3])
                || s[2].IsSymbolic || s[3].IsSymbolic)
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>The start of a rank-4 Slice along the channels, or null for any other slice.</summary>
    private static long? ChannelSlice(Node slice)
    {
        var x = slice.Inputs[0];
        return x.Shape.Rank == 4 && NormalizeAxis(slice.Attributes.Get<int>("axis"), 4) == 1 ? slice.Attributes.Get<long>("start") : null;
    }

    /// <summary>
    /// True when channel slices of <paramref name="source"/> read by <paramref name="concat"/> all sit at
    /// <paramref name="baseChannel"/> + their start, and the concat inputs covering the source's channel range are exactly such slices.
    /// </summary>
    private static bool SliceSourceFits(Node concat, long[] offsets, Value source, long baseChannel)
    {
        var s = source.Shape;
        if (s.Rank != 4 || s[1].IsSymbolic || baseChannel < 0 || baseChannel + s[1].Fixed > concat.Output.Shape[1].Fixed)
        {
            return false;
        }

        long end = baseChannel + s[1].Fixed;
        for (int j = 0; j < offsets.Length; j++)
        {
            var x = concat.Inputs[j];
            long xEnd = offsets[j] + x.Shape[1].Fixed;
            long? start = x.Producer is { Op.Name: "Slice" } p && p.Inputs[0] == source ? ChannelSlice(p) : null;
            bool slice = start is not null;
            bool consistent = slice && offsets[j] - start!.Value == baseChannel;
            bool overlaps = offsets[j] < end && xEnd > baseChannel;
            if ((slice && !consistent) || (overlaps && !consistent) || x == source)
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>True when <paramref name="v"/> may live in <paramref name="concat"/>'s output: produced here, rank-4 f32 of its batch and size.</summary>
    private bool CanWriteInPlace(Value v, Node concat)
    {
        var s = v.Shape;
        var y = concat.Output.Shape;
        return v.Kind == ValueKind.Intermediate && v.Producer is { } p && p.Op.Name != "Concat" && _segment.Nodes.Contains(p)
            && !_segment.Outputs.Contains(v) && v.Type == Tensors.DataType.F32 && s.Rank == 4 && s[0].Equals(y[0]) && !s[1].IsSymbolic
            && s[2].Equals(y[2]) && s[3].Equals(y[3]);
    }

    /// <summary>
    /// Turns the new channels-last output <paramref name="y"/> of value <paramref name="v"/> (its producer's output, after the
    /// epilogue's absorbed nodes) into a view of its planned concat's output, when there is a plan: the producer then writes
    /// with the concat's pixel stride. <paramref name="y"/> must not be touched by a step or viewed yet; its own buffer is dropped.
    /// The producer's op must take channels-last output views with a uniform pixel stride (<see cref="ChannelsLast.UniformPixels"/>).
    /// </summary>
    private bool PlaceInConcat(Value v, TRef y)
    {
        // A width of 1 is left alone: ChannelsLast.PixelStride then falls back to the view's own channels, so a channel range of
        // the concat would not have uniform pixels and the producers' OutputPixelStride would throw.
        if (!_concatSlots.TryGetValue(v, out var slot) || !ChannelsLast.Is(y) || y.Dims[3] == 1 || y.Offset != 0 || !y.Buf.InArena
            || y.Buf.First != int.MaxValue || y.Buf.Pinned)
        {
            return false;
        }

        if (!_concatOutputs.TryGetValue(slot.Concat, out var output))
        {
            output = NewChannelsLast(slot.Concat.Output);
            _concatOutputs[slot.Concat] = output;
        }

        if (y.Sym != output.Sym || y.Dims[0] != output.Dims[0] || y.Dims[2] != output.Dims[2] || y.Dims[3] != output.Dims[3]
            || slot.Channel + y.Dims[1] > output.Dims[1])
        {
            return false;
        }

        _bufs.Remove(y.Buf);
        y.Buf = output.Buf;
        y.Strides = (long[])output.Strides.Clone();
        y.Offset = output.Offset + slot.Channel;
        return true;
    }

    /// <summary>
    /// A planned concat whose output some producer already writes: copies only the inputs that are not in place (none when
    /// all are); false when no producer wrote into it.
    /// </summary>
    private bool TryLowerConcatInPlace(Node n)
    {
        if (!_concatOutputs.TryGetValue(n, out var y))
        {
            return false;
        }

        var pending = new List<TRef>();
        var offsets = new List<long>();
        long channel = 0;
        foreach (var input in n.Inputs)
        {
            var x = Ref(input);
            bool inPlace = x.Buf == y.Buf && x.Offset == y.Offset + channel && x.Sym == y.Sym && x.Strides.AsSpan().SequenceEqual(y.Strides);
            if (!inPlace)
            {
                pending.Add(x);
                offsets.Add(channel);
            }

            channel += x.Dims[1];
        }

        if (pending.Count > 0)
        {
            AddStep(new ConcatOp([.. pending], y, 1, [.. offsets]), [.. pending, y]);
        }

        _refs[n.Output] = y;
        return true;
    }
}
