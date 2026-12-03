using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// Channel concatenations read only by convolutions, which read their input channels from the concatenation's parts instead
/// (conv_cm <c>X2_C0</c>; conv_cl stages each part into its channel range of the staged input, #537), so the concatenation is
/// never materialized. RAFT's ConvGRU <c>cat([h, x])</c> / <c>cat([r * h, x])</c>
/// share x between four concatenations per refinement step; computing the parts in place (<see cref="PlanConcatSlices(List{LoweringUnit})"/>)
/// can serve only one of them, the others copied x (8 MB) each.
/// </summary>
internal sealed partial class GraphLowerer
{
    /// <summary>
    /// A concatenation that its conv readers read from its parts: two, or (#567) more when every reader is a scaled conv_cl
    /// convolution.
    /// </summary>
    private sealed record ConvConcatParts(Node Concat, Value[] Parts)
    {
        /// <summary>The first part (conv_cm's x).</summary>
        public Value First => Parts[0];

        /// <summary>The second part (conv_cm's x2; two-part concatenations only).</summary>
        public Value Second => Parts[1];

        /// <summary>The channels of the first part.</summary>
        public long FirstChannels => Parts[0].Shape[1].Fixed;
    }

    /// <summary>Concatenation output → its parts (<see cref="PlanConvConcatInputs"/>).</summary>
    private readonly Dictionary<Value, ConvConcatParts> _convConcats = [];

    /// <summary>The conv readers of each planned concatenation, by its output.</summary>
    private readonly Dictionary<Value, List<Node>> _convConcatReaders = [];

    /// <summary>
    /// Plans the concatenations read from their parts: rank 4 along the channel axis, two f32 parts of static channel / map extents
    /// (the first a multiple of 8 channels), not a segment output, and every reader a convolution taking it as input 0 that lowers
    /// on conv_cm (<see cref="ConvMatrixReadsParts"/>) or on conv_cl (<see cref="ChooseConvChannelsLast"/>: fast matrix precision's
    /// scaled form, reduced precision; its staging pass stages each part into its channel range, #537). A concatenation with a
    /// single conv_cl reader of the unscaled form is planned by <see cref="PlanChannelsLastConcats"/> first. Off with
    /// <c>SHARPLIGHT_NO_CONV_CONCAT_INPUTS=1</c>.
    /// </summary>
    private void PlanConvConcatInputs(List<LoweringUnit> units)
    {
        if (!DiagnosticSwitches.ConvConcatInputs)
        {
            return;
        }

        var readers = new Dictionary<Value, List<(Node Node, int Index)>>();
        var concats = new List<Node>();
        var producers = new Dictionary<Value, Node>();
        var unitOf = new Dictionary<Value, LoweringUnit>();
        foreach (var unit in units)
        {
            foreach (var node in unit.Nodes)
            {
                if (node.Op.Name == "Concat")
                {
                    concats.Add(node);
                }

                foreach (var output in node.Outputs)
                {
                    producers[output] = node;
                    unitOf[output] = unit;
                }

                for (int i = 0; i < node.Inputs.Length; i++)
                {
                    if (!readers.TryGetValue(node.Inputs[i], out var list))
                    {
                        readers[node.Inputs[i]] = list = [];
                    }

                    list.Add((node, i));
                }
            }
        }

        foreach (var concat in concats)
        {
            var y = concat.Output;
            int axis = concat.Attributes.Get<int>("axis");
            if (axis < 0)
            {
                axis += y.Rank;
            }

            if (axis != 1 || y.Rank != 4 || concat.Inputs.Length < 2 || concat.Inputs.Distinct().Count() != concat.Inputs.Length || _segmentOutputs.Contains(y)
                || _channelsLastConcats.ContainsKey(y) || _channelsLastParts.ContainsKey(y) || y.Type != DataType.F32
                || concat.Inputs.Any(i => i.Type != DataType.F32 || i.Rank != 4 || i.Shape.Dims.Skip(1).Any(d => d.IsSymbolic))
                || concat.Inputs.SkipLast(1).Any(i => i.Shape[1].Fixed % 8 != 0) || !readers.TryGetValue(y, out var uses) || uses.Count == 0
                || !uses.All(u => u.Index == 0 && u.Node.Op.Name == "Conv" && u.Node.Inputs[1] != y && (ChooseConvChannelsLast(u.Node) is not null || ConvMatrixReadsParts(u.Node))))
            {
                continue;
            }

            // More than two parts (#567): only for scaled conv_cl readers, and only where at most one part is not written by its
            // producer (each such part costs a stage launch; materializing in f32 costs one stage of the whole concatenation).
            if (concat.Inputs.Length > 2 && (!DiagnosticSwitches.ConvChannelsLastScaledConcat || !uses.All(u => ChooseConvChannelsLast(u.Node) is { Scaled: true })
                || ScaledConcatTargets(concat, producers).Count(t => !WritesScaledOutput(t.Target, unitOf)) > 1))
            {
                continue;
            }

            _convConcats[y] = new ConvConcatParts(concat, [.. concat.Inputs]);
            _convConcatReaders[y] = [.. uses.Select(u => u.Node)];
        }
    }

    /// <summary>
    /// The values whose producers can write <paramref name="concat"/>'s scaled form in place, in channel order (#567): each part, or
    /// for consecutive parts that are channel slices covering one value in order (a C2f block's Split of its first conv's output),
    /// that value; with each one's channel offset in the concatenation and the parts it covers. Consecutive slices that cover only the
    /// first channels of a value whose remaining channels still fit in the concatenation (PSA's Split, whose other half is not a part,
    /// #574) also give that value: it then writes over the following parts' ranges (<see cref="PlanScaledConcatTargets"/> checks that
    /// those are written after every read of the overlapping channels).
    /// </summary>
    private static List<(Value Target, long Channel, Value[] Parts)> ScaledConcatTargets(Node concat, Dictionary<Value, Node> producers)
    {
        var targets = new List<(Value, long, Value[])>();
        long channel = 0;
        Value[] parts = [.. concat.Inputs];
        long total = parts.Sum(p => p.Shape[1].Fixed);
        for (int i = 0; i < parts.Length;)
        {
            int covered = 1;
            var target = parts[i];
            if (ChannelSliceOf(parts[i], producers) is ({ } source, 0, _))
            {
                long next = 0;
                int j = i;
                while (j < parts.Length && ChannelSliceOf(parts[j], producers) is var (s, start, length) && s == source && start == next)
                {
                    next += length;
                    j++;
                    if (next == source.Shape[1].Fixed)
                    {
                        target = source;
                        covered = j - i;
                        break;
                    }
                }

                if (target != source && j < parts.Length && channel + source.Shape[1].Fixed <= total)
                {
                    target = source;
                    covered = j - i;
                }
            }

            targets.Add((target, channel, parts[i..(i + covered)]));
            channel += parts[i..(i + covered)].Sum(p => p.Shape[1].Fixed);
            i += covered;
        }

        return targets;
    }

    /// <summary>The (source, start, length) of <paramref name="v"/> when it is a Slice along the channels of a rank-4 value.</summary>
    private static (Value Source, long Start, long Length)? ChannelSliceOf(Value v, Dictionary<Value, Node> producers)
    {
        if (!producers.TryGetValue(v, out var slice) || slice.Op.Name != "Slice" || slice.Inputs[0].Rank != 4 || slice.Inputs[0].Shape[1].IsSymbolic)
        {
            return null;
        }

        int axis = slice.Attributes.Get<int>("axis");
        return axis is 1 or -3 ? (slice.Inputs[0], slice.Attributes.Get<long>("start"), slice.Attributes.Get<long>("length")) : null;
    }

    /// <summary>
    /// True when the unit producing <paramref name="v"/> is one that stores a scaled channels-last output (<see cref="ScaledOutputFor"/>):
    /// a scaled conv_cl convolution, a conv_cm convolution (#587), a float depthwise convolution (conv_dw), a pool or a 2-D Resize (#573). Decided on the graph alone (planning only).
    /// With <paramref name="plain"/> the plain form's producers (#575): a plain conv_cl convolution instead of a scaled one.
    /// </summary>
    private bool WritesScaledOutput(Value v, Dictionary<Value, LoweringUnit> unitOf, bool plain = false)
    {
        if (!unitOf.TryGetValue(v, out var unit))
        {
            return false;
        }

        var node = unit.ConvHead is { } head && unit.FusedOutputs is [var output] && output == v ? head : unit.Node;
        if (node is null || !node.Outputs.Contains(v) && node != unit.ConvHead || v.Rank != 4 || v.Type != DataType.F32)
        {
            return false;
        }

        return node.Op.Name switch
        {
            "Pool" => true,
            "Resize" => node.Inputs[0].Rank == 4 && node.Inputs[0].Type == DataType.F32,
            "Conv" => ChooseConvChannelsLast(node) is { } form && form.Scaled != plain || LowersOnConvMatrix(node)
                      || (node.Inputs[1].Rank == 4 && !node.Inputs[0].Shape[1].IsSymbolic && node.Attributes.Get("groups", 1L) == node.Inputs[0].Shape[1].Fixed && node.Inputs[1].Shape[1].Fixed == 1
                          && !node.Inputs[1].Type.IsQuantized),
            _ => false,
        };
    }

    /// <summary>
    /// A value whose producer writes its scaled channels-last form into a planned concatenation's (#567): the concatenation, the
    /// value's channel offset there, the parts it covers (itself, or its channel slices), and whether only scaled conv_cl
    /// convolutions read it and those parts (so its f32 form need not be stored, given their weights split). <c>Overlap</c>: channel
    /// slices of a value that covers the following parts' ranges too (#574), with their channel offsets in the value; their scaled readers
    /// read the concatenation's range before those parts are written.
    /// </summary>
    private sealed record ScaledConcatTarget(Node Concat, long Channel, Value[] Parts, bool Only, (Value Slice, long Start)[] Overlap);

    /// <summary>Values whose producers write into a concatenation's scaled form, by value (<see cref="PlanScaledConcatTargets"/>).</summary>
    private readonly Dictionary<Value, ScaledConcatTarget> _scaledConcatTargets = [];

    /// <summary>The scaled forms (f16 items, exponent bytes) of planned concatenations their parts' producers write, by concatenation output.</summary>
    private readonly Dictionary<Value, (TensorRef X, TensorRef Exponents)> _scaledConcatTensors = [];

    /// <summary>Parts of planned concatenations whose producers wrote them into the concatenation's scaled form (not staged again).</summary>
    private readonly HashSet<Value> _scaledConcatWritten = [];

    /// <summary>
    /// Plans which parts of the concatenations read from their parts by scaled conv_cl convolutions alone are written into the
    /// concatenation's scaled form by their producers (#567, <see cref="ScaledOutputFor"/>): a part, or the value whose channel slices
    /// consecutive parts are. The value's own scaled conv_cl readers then read its channel range of that form. Off with
    /// <c>SHARPLIGHT_CONV_CL_SCALED_CONCAT=0</c> or without producer writes (<c>SHARPLIGHT_CONV_CL_SCALED_SHARED=0|stage</c>).
    /// </summary>
    private void PlanScaledConcatTargets(List<LoweringUnit> units)
    {
        if (!DiagnosticSwitches.ConvChannelsLastScaledConcat || !DiagnosticSwitches.ConvChannelsLastScaledProducers || _convConcats.Count == 0)
        {
            return;
        }

        var readers = new Dictionary<Value, List<Node>>();
        var producers = new Dictionary<Value, Node>();
        var unitOf = new Dictionary<Value, LoweringUnit>();
        foreach (var unit in units)
        {
            foreach (var node in unit.Nodes)
            {
                foreach (var output in node.Outputs)
                {
                    producers[output] = node;
                    unitOf[output] = unit;
                }

                foreach (var input in node.Inputs)
                {
                    if (!readers.TryGetValue(input, out var list))
                    {
                        readers[input] = list = [];
                    }

                    list.Add(node);
                }
            }
        }

        foreach (var (y, parts) in _convConcats)
        {
            var concatReaders = readers.GetValueOrDefault(y) ?? [];
            long items = Bound(y.Shape[0]) * y.Shape[1].Fixed * y.Shape[2].Fixed * y.Shape[3].Fixed / 8;
            if (concatReaders.Count == 0 || !concatReaders.All(r => ChooseConvChannelsLast(r) is { Scaled: true }) || items >= int.MaxValue)
            {
                continue;
            }

            foreach (var (target, channel, covered) in ScaledConcatTargets(parts.Concat, producers))
            {
                if (_scaledConcatTargets.ContainsKey(target) || _segmentOutputs.Contains(target) || covered.Any(_segmentOutputs.Contains) || channel % 8 != 0
                    || target.Type != DataType.F32 || target.Shape[1].Fixed % 8 != 0 || !WritesScaledOutput(target, unitOf))
                {
                    continue;
                }

                // Read only through the concatenation and by scaled conv_cl convolutions (directly or through the covered slices).
                bool ScaledReadersOnly(Value v) => (readers.GetValueOrDefault(v) ?? []).All(r => r == parts.Concat
                    || (_scaledConvInputs.TryGetValue(v, out var scaled) && scaled.Contains(r)));
                bool only = covered.All(ScaledReadersOnly)
                            && (covered is [var single] && single == target || (readers.GetValueOrDefault(target) ?? []).All(r => r.Op.Name == "Slice" && covered.Contains(r.Output)));
                (Value, long)[] overlap = [];
                long coveredChannels = covered.Sum(p => p.Shape[1].Fixed);
                if (coveredChannels < target.Shape[1].Fixed)
                {
                    if (OverlapSlices(parts.Concat, target, channel, coveredChannels, covered, readers, producers) is not { } slices)
                    {
                        continue;
                    }

                    overlap = slices;
                    only = false;
                }

                _scaledConcatTargets[target] = new ScaledConcatTarget(parts.Concat, channel, covered, only, overlap);
            }
        }
    }

    /// <summary>
    /// The other channel slices of <paramref name="source"/>, whose producer writes all its channels into <paramref name="concat"/>'s scaled
    /// form from <paramref name="channel"/> although its slices there (<paramref name="covered"/>) cover only the first
    /// <paramref name="coveredChannels"/> (PSA, #574: the Split's second half is read by attention and its residual Add, the concatenation's
    /// second part is the block's output); null when that is unsafe. The remaining channels land on the following parts' ranges, so every
    /// part overlapping them must be computed from <paramref name="source"/> after every scaled conv_cl read of those channels (its producer
    /// or its stage then writes over them later), and nothing but channel slices of whole 8-channel items may read the value's scaled form.
    /// </summary>
    private (Value Slice, long Start)[]? OverlapSlices(Node concat, Value source, long channel, long coveredChannels, Value[] covered,
        Dictionary<Value, List<Node>> readers, Dictionary<Value, Node> producers)
    {
        if (coveredChannels % 8 != 0 || _scaledConvInputs.ContainsKey(source))
        {
            return null;
        }

        var slices = new List<(Value, long)>();
        var scaledReads = new List<Node>();
        foreach (var reader in readers.GetValueOrDefault(source) ?? [])
        {
            if (covered.Contains(reader.Output))
            {
                continue;
            }

            if (reader.Op.Name != "Slice")
            {
                // f32 readers read the value's own output; nothing else may read the shared scaled form.
                continue;
            }

            if (ChannelSliceOf(reader.Output, producers) is not var (_, start, length))
            {
                continue;
            }

            var slice = reader.Output;
            var scaled = _scaledConvInputs.GetValueOrDefault(slice);
            if (scaled is null)
            {
                continue;
            }

            if (start % 8 != 0 || length % 8 != 0 || _segmentOutputs.Contains(slice) || _scaledConcatTargets.ContainsKey(slice)
                || _convConcats.Values.Any(c => c.Parts.Contains(slice)))
            {
                return null;
            }

            slices.Add((slice, start));
            if (start + length > coveredChannels)
            {
                scaledReads.AddRange(scaled);
            }
        }

        // The parts the remaining channels land on, and the nodes each is computed from.
        long end = channel + source.Shape[1].Fixed;
        long offset = 0;
        foreach (var part in concat.Inputs)
        {
            long partEnd = offset + part.Shape[1].Fixed;
            if (partEnd > channel + coveredChannels && offset < end)
            {
                var ancestors = AncestorsOf(part, producers);
                if (!ancestors.Contains(source) || !scaledReads.All(r => ancestors.Contains(r.Output)))
                {
                    return null;
                }
            }

            offset = partEnd;
        }

        return [.. slices];
    }

    /// <summary><paramref name="value"/> and every value it is computed from.</summary>
    private static HashSet<Value> AncestorsOf(Value value, Dictionary<Value, Node> producers)
    {
        var seen = new HashSet<Value>();
        var stack = new Stack<Value>([value]);
        while (stack.TryPop(out var v))
        {
            if (seen.Add(v) && producers.TryGetValue(v, out var node))
            {
                foreach (var input in node.Inputs)
                {
                    stack.Push(input);
                }
            }
        }

        return seen;
    }

    /// <summary>
    /// The scaled forms of planned concatenations live until the last scaled reader of a value whose range of them it reads (#567):
    /// the concatenation's own last reader, or a later reader of one of its parts.
    /// </summary>
    private void ExtendScaledConcatTargets()
    {
        foreach (var (target, plan) in _scaledConcatTargets)
        {
            var root = RootOf(plan.Concat.Output);
            if (!_lastUse.TryGetValue(root, out int last))
            {
                continue;
            }

            foreach (var value in plan.Parts.Append(target).Concat(plan.Overlap.Select(o => o.Slice)))
            {
                if (_lastUse.TryGetValue(RootOf(value), out int used) && used > last)
                {
                    last = used;
                }
            }

            _lastUse[root] = last;
        }
    }

    /// <summary>
    /// The scaled form of planned concatenation <paramref name="concat"/> (f16 items [N][H][W][C] and exponent planes [N][C / 8][H][W]),
    /// allocated by its first writer and released with the concatenation.
    /// </summary>
    private (TensorRef X, TensorRef Exponents) ScaledConcatTensors(Node concat)
    {
        var y = concat.Output;
        if (_scaledConcatTensors.TryGetValue(y, out var tensors))
        {
            return tensors;
        }

        var shape = BoundShape(y.Shape);
        var x = ChannelsLastScratch(y.Shape, DataType.F16, y);
        var exponents = RootScratch(DataType.U8, [shape[0], shape[1] * shape[2] * shape[3] / 8], y.Shape.Symbol, y);
        _scaledConcatTensors[y] = (x, exponents);
        return (x, exponents);
    }

    /// <summary>
    /// The channels [<paramref name="channel"/>, + <paramref name="channels"/>) of a scaled form (<paramref name="x"/>, <paramref name="exponents"/>):
    /// items with x's pixel stride, exponent planes with x's batch stride (conv_cl reads them with <c>XE_N</c>, producers write them with
    /// <c>YS_PS</c> / <c>YS_EN</c>).
    /// </summary>
    private static (TensorRef X, TensorRef Exponents) ScaledChannelRange(TensorRef x, TensorRef exponents, long channel, long channels)
    {
        long pixels = x.Shape[2] * x.Shape[3];
        return (x with { ByteOffset = x.ByteOffset + channel * 2, Shape = [x.Shape[0], channels, x.Shape[2], x.Shape[3]] },
            exponents with { ByteOffset = exponents.ByteOffset + channel / 8 * pixels, Shape = [exponents.Shape[0], channels / 8 * pixels] });
    }

    /// <summary>
    /// The scaled output a producer of <paramref name="output"/> writes into its planned concatenation's scaled form (#567), with the
    /// views of the covered parts registered for their scaled readers; null when <paramref name="output"/> has no such plan.
    /// </summary>
    private (TensorRef X, TensorRef Exponents, bool Only)? ScaledConcatOutputFor(Value output, TensorRef y)
    {
        if (!_scaledConcatTargets.TryGetValue(output, out var plan) || _scaledStaged.ContainsKey(output) || plan.Parts.Any(_scaledConcatWritten.Contains))
        {
            return null;
        }

        var (cx, ce) = ScaledConcatTensors(plan.Concat);
        var (x, exponents) = ScaledChannelRange(cx, ce, plan.Channel, y.Shape[1]);
        x = x with { Shape = (long[])y.Shape.Clone(), Symbol = y.Symbol };
        exponents = exponents with { Shape = [y.Shape[0], exponents.Shape[1]], Symbol = y.Symbol };
        _scaledStaged[output] = (x, exponents);
        long channel = plan.Channel;
        foreach (var part in plan.Parts)
        {
            _scaledConcatWritten.Add(part);
            if (part != output)
            {
                var view = ScaledChannelRange(cx, ce, channel, part.Shape[1].Fixed);
                _scaledStaged[part] = (view.X with { Shape = [y.Shape[0], .. view.X.Shape[1..]], Symbol = y.Symbol },
                    view.Exponents with { Shape = [y.Shape[0], view.Exponents.Shape[1]], Symbol = y.Symbol });
            }

            channel += part.Shape[1].Fixed;
        }

        // Slices of the remaining channels (#574) read their range before the following parts are written over it.
        foreach (var (slice, start) in plan.Overlap)
        {
            var view = ScaledChannelRange(cx, ce, plan.Channel + start, slice.Shape[1].Fixed);
            _scaledStaged[slice] = (view.X with { Shape = [y.Shape[0], .. view.X.Shape[1..]], Symbol = y.Symbol },
                view.Exponents with { Shape = [y.Shape[0], view.Exponents.Shape[1]], Symbol = y.Symbol });
        }

        // y itself is not stored when only scaled conv_cl convolutions read it, the concatenation's and its own, whose weights all split.
        var convReaders = _scaledConvInputs.Where(e => e.Key == output || plan.Parts.Contains(e.Key)).SelectMany(e => e.Value);
        var concatReaders = _convConcatReaders.GetValueOrDefault(plan.Concat.Output) ?? [];
        bool only = DiagnosticSwitches.ConvChannelsLastScaledSkipF32 && plan.Only && RootOf(output) == output
                    && convReaders.Concat(concatReaders).All(r => SplitWeights(r.Inputs[1], Ref(r.Inputs[1]), r.Inputs[1].Shape[2].Fixed * r.Inputs[1].Shape[3].Fixed) is not null);
        return (x, exponents, only);
    }

    /// <summary>The parts of a planned concatenation live until its last conv reader (it has no memory of its own).</summary>
    private void ExtendConvConcatParts()
    {
        foreach (var (y, parts) in _convConcats)
        {
            if (!_lastUse.TryGetValue(RootOf(y), out int last))
            {
                continue;
            }

            foreach (var part in parts.Parts)
            {
                var root = RootOf(part);
                if (_lastUse.TryGetValue(root, out int current) && last > current)
                {
                    _lastUse[root] = last;
                }
            }
        }
    }

    /// <summary>
    /// True when <paramref name="conv"/> lowers on conv_cm (one group, not channels-last, depthwise or narrow, a matrix form for its
    /// shape), the path that reads a concatenation's parts. Mirrors <see cref="LowerConv2d"/> and <see cref="TryLowerConvMatrix"/>.
    /// </summary>
    private bool ConvMatrixReadsParts(Node conv) => conv.Attributes.Get("groups", 1L) == 1 && LowersOnConvMatrix(conv);

    /// <summary>
    /// True when <paramref name="conv"/> lowers on conv_cm (not channels-last, depthwise or narrow, a matrix form for its shape), decided
    /// on the graph alone. Mirrors <see cref="LowerConv2d"/> and <see cref="TryLowerConvMatrix"/>.
    /// </summary>
    private bool LowersOnConvMatrix(Node conv)
    {
        var x = conv.Inputs[0];
        var w = conv.Inputs[1];
        if (x.Rank != 4 || w.Rank != 4 || conv.Output.Rank != 4 || w.Type.IsQuantized || x.Shape[1].IsSymbolic
            || w.Shape.Dims.Any(d => d.IsSymbolic) || conv.Output.Shape.Dims.Skip(1).Any(d => d.IsSymbolic) || ChooseConvChannelsLast(conv) is not null)
        {
            return false;
        }

        long groups = conv.Attributes.Get("groups", 1L);
        long outputs = w.Shape[0].Fixed;
        if (groups == x.Shape[1].Fixed && w.Shape[1].Fixed == 1 || groups == 1 && outputs <= ConvNarrowMaxOutputs && !DiagnosticSwitches.NoNarrowConv
            || WeightFormat(w.Type) is not { } format)
        {
            return false;
        }

        long k = w.Shape[1].Fixed * w.Shape[2].Fixed * w.Shape[3].Fixed;
        long columns = conv.Output.Shape[2].Fixed * conv.Output.Shape[3].Fixed;
        bool splitWeights = !HalfActivations && w.Type == DataType.F32 && (_opt.Has(DeviceFeatures.MatrixF16) || SmallFragments)
                            && w.Kind is ValueKind.Weight or ValueKind.Constant;
        return ChooseConvMatrixForm(k, outputs / groups, columns, format, Bound(x.Shape[0]), groups, splitWeights) is not null;
    }

    /// <summary>
    /// Lowers <paramref name="conv"/> on a materialized copy of its planned concatenation input (a conv whose lowering did not
    /// take conv_cm after all): the copy is a scratch tensor of this conv only.
    /// </summary>
    private void LowerConvOnMaterializedConcat(Node conv, ConvEpilogue? fused, ConvConcatParts parts)
    {
        var y = parts.Concat.Output;
        var dst = Temp(DataType.F32, BoundShape(y.Shape), y.Shape.Symbol);
        long offset = 0;
        foreach (var part in parts.Parts)
        {
            var src = Ref(part);
            var shape = (long[])dst.Shape.Clone();
            shape[1] = src.Shape[1];
            EmitCopy(src, dst with { ByteOffset = dst.ByteOffset + offset * dst.Strides[1] * 4, Shape = shape }, $"concat {y.Name}", [parts.Concat]);
            offset += src.Shape[1];
        }

        _refs[y] = dst;
        try
        {
            LowerConv2d(conv, fused);
        }
        finally
        {
            _refs.Remove(y);
        }
    }
}
