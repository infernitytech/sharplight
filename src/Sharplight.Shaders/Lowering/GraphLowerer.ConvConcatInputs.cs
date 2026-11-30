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
public sealed partial class GraphLowerer
{
    /// <summary>A concatenation of two parts that its conv readers read from the parts.</summary>
    private sealed record ConvConcatParts(Node Concat, Value First, Value Second, long FirstChannels);

    /// <summary>Concatenation output → its parts (<see cref="PlanConvConcatInputs"/>).</summary>
    private readonly Dictionary<Value, ConvConcatParts> _convConcats = [];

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
        foreach (var unit in units)
        {
            foreach (var node in unit.Nodes)
            {
                if (node.Op.Name == "Concat")
                {
                    concats.Add(node);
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

            if (axis != 1 || y.Rank != 4 || concat.Inputs.Length != 2 || concat.Inputs[0] == concat.Inputs[1] || _segmentOutputs.Contains(y)
                || _channelsLastConcats.ContainsKey(y) || _channelsLastParts.ContainsKey(y) || y.Type != DataType.F32
                || concat.Inputs.Any(i => i.Type != DataType.F32 || i.Rank != 4 || i.Shape.Dims.Skip(1).Any(d => d.IsSymbolic))
                || concat.Inputs[0].Shape[1].Fixed % 8 != 0 || !readers.TryGetValue(y, out var uses) || uses.Count == 0
                || !uses.All(u => u.Index == 0 && u.Node.Op.Name == "Conv" && u.Node.Inputs[1] != y && (ChooseConvChannelsLast(u.Node) is not null || ConvMatrixReadsParts(u.Node))))
            {
                continue;
            }

            _convConcats[y] = new ConvConcatParts(concat, concat.Inputs[0], concat.Inputs[1], concat.Inputs[0].Shape[1].Fixed);
        }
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

            foreach (var part in new[] { parts.First, parts.Second })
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
    private bool ConvMatrixReadsParts(Node conv)
    {
        var x = conv.Inputs[0];
        var w = conv.Inputs[1];
        if (x.Rank != 4 || w.Rank != 4 || conv.Output.Rank != 4 || conv.Attributes.Get("groups", 1L) != 1 || w.Type.IsQuantized
            || w.Shape.Dims.Any(d => d.IsSymbolic) || conv.Output.Shape.Dims.Skip(1).Any(d => d.IsSymbolic) || ChooseConvChannelsLast(conv) is not null)
        {
            return false;
        }

        long outputs = w.Shape[0].Fixed;
        if ((outputs <= ConvNarrowMaxOutputs && !DiagnosticSwitches.NoNarrowConv) || WeightFormat(w.Type) is not { } format)
        {
            return false;
        }

        long k = w.Shape[1].Fixed * w.Shape[2].Fixed * w.Shape[3].Fixed;
        long columns = conv.Output.Shape[2].Fixed * conv.Output.Shape[3].Fixed;
        bool splitWeights = !HalfActivations && w.Type == DataType.F32 && (_opt.Has(DeviceFeatures.MatrixF16) || SmallFragments)
                            && w.Kind is ValueKind.Weight or ValueKind.Constant;
        return ChooseConvMatrixForm(k, outputs, columns, format, Bound(x.Shape[0]), 1, splitWeights) is not null;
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
        foreach (var part in new[] { parts.First, parts.Second })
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
