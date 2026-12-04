using System.Globalization;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Causal convs whose v channels are stored as bf16 at prefill sizes (<see cref="PlanConvValueBf16"/>), by conv node: the delta rule
    /// reading them and the view nodes from the conv output to its v (in order).
    /// </summary>
    private readonly Dictionary<Node, (Node Delta, Node[] VViews)> _convValueTargets = [];

    /// <summary>The conv-written v planes (<see cref="_bf16Planes"/> entries keyed by a delta rule's v), whose readers are the delta rule's kernels.</summary>
    private readonly HashSet<Value> _convValuePlanes = [];

    /// <summary>
    /// Finds the gated delta rules (every form: single, multi-sequence, rollback) whose v is a view (slices and reshapes) of a causal
    /// conv1d's output that nothing else reads (#1248: the gated DeltaNet layer's mixed q / k / v conv). Only under
    /// <see cref="MatrixPrecision.Reduced"/>: v feeds the recurrent state, which the other precisions keep f32-accurate. Those convs
    /// then store v as bf16 from <see cref="NormCopyPrefillMinRows"/> step rows on (<see cref="ConvValueBf16"/>), and the rule's
    /// kernels load it so (<see cref="DeltaValueBf16MinRows"/>). <c>SHARPLIGHT_CONV_V_BF16=0</c> disables it.
    /// </summary>
    private void PlanConvValueBf16(Dictionary<Value, List<Node>> consumers)
    {
        // Batch-invariant serving (#1472): no bf16 store that only steps from NormCopyPrefillMinRows rows take.
        if (!DiagnosticSwitches.ConvValueBf16 || !_opt.Compile.AllowReducedPrecision || !_opt.Has(DeviceFeatures.Float16) || _opt.Compile.BatchInvariant)
        {
            return;
        }

        bool SingleUse(Value v) => consumers.TryGetValue(v, out var readers) && readers.Count == 1 && !_segmentOutputs.Contains(v);

        foreach (var delta in _seg.Nodes)
        {
            if (delta.Op.Name != "GatedDeltaRule")
            {
                continue;
            }

            var vViews = ConvViews(delta.Inputs[2], out var conv);
            var qViews = ConvViews(DeltaOperandSource(delta, 0), out var convQ);
            var kViews = ConvViews(DeltaOperandSource(delta, 1), out var convK);
            if (conv is null || vViews is not { Length: > 0 } || _convValueTargets.ContainsKey(conv) || _segmentOutputs.Contains(conv.Output))
            {
                continue;
            }

            // Nothing but the rule may read the v channels: the conv output's readers are the first views of the rule's q / k / v chains
            // (q / k from the same conv), and every view of the v chain (the last one: v itself) has one reader.
            var firsts = new List<Node> { vViews[0] };
            if (convQ == conv && qViews is { Length: > 0 })
            {
                firsts.Add(qViews[0]);
            }

            if (convK == conv && kViews is { Length: > 0 })
            {
                firsts.Add(kViews[0]);
            }

            if (!consumers.TryGetValue(conv.Output, out var readers) || !readers.All(firsts.Contains) || !vViews.All(view => SingleUse(view.Output))
                || delta.Inputs.Count(i => i == delta.Inputs[2]) != 1)
            {
                continue;
            }

            _convValueTargets[conv] = (delta, vViews);
        }
    }

    /// <summary>
    /// The macros with which conv <paramref name="conv"/> (output <paramref name="y"/>, dense [T, C]) stores its delta rule's v as bf16
    /// from a step size on (<c>V16_MIN</c>, <c>V_C0</c>, <c>V_C1</c> in recurrent.slang <c>conv_store</c>; empty: f32), and the plane
    /// it registers for the rule (<see cref="_bf16Planes"/>): v [T, HV, DV] must be rows of y (row stride C, dense heads, starting at a
    /// channel). The bf16 values of a row lie in the first half of the row's v bytes, so the q / k channels stay untouched.
    /// </summary>
    private Dictionary<string, string> ConvValueBf16(Node conv, TensorRef y)
    {
        var none = new Dictionary<string, string>();
        if (!_convValueTargets.TryGetValue(conv, out var target) || y.Rank != 2 || !y.IsDense || y.Type != DataType.F32)
        {
            return none;
        }

        long channels = y.Shape[1];
        if (ReplayViews(y, target.VViews) is not { Rank: 3 } v || v.Buffer != y.Buffer || v.Type != DataType.F32 || v.Strides[0] != channels
            || v.Strides[2] != 1 || v.Strides[1] != v.Shape[2] || (v.ByteOffset - y.ByteOffset) % 4 != 0)
        {
            return none;
        }

        long c0 = (v.ByteOffset - y.ByteOffset) / 4;
        long c1 = c0 + (v.Shape[1] * v.Shape[2]);
        if (c0 < 0 || c1 > channels)
        {
            return none;
        }

        long minRows = NormCopyPrefillMinRows;
        _bf16Planes[target.Delta.Inputs[2]] = new Bf16Plane { Ref = v, MinRows = minRows };
        _convValuePlanes.Add(target.Delta.Inputs[2]);
        return new Dictionary<string, string>
        {
            ["V16_MIN"] = minRows.ToString(CultureInfo.InvariantCulture),
            ["V_C0"] = c0.ToString(CultureInfo.InvariantCulture),
            ["V_C1"] = c1.ToString(CultureInfo.InvariantCulture),
        };
    }

    /// <summary>
    /// The step size from which delta rule <paramref name="delta"/> loads its v (<paramref name="v"/>, as the rule reads it) as bf16
    /// (<c>V16_MIN</c> in state16.slang <c>v_load</c> and delta_chunk_rows.cu; 0: never), when its conv stored it so
    /// (<see cref="ConvValueBf16"/>); marks the plane read. Throws when the rule would read the plane through another view (a planning
    /// error: it would load bf16 bytes as f32).
    /// </summary>
    private long DeltaValueBf16MinRows(Node delta, TensorRef v)
    {
        var value = delta.Inputs[2];
        if (!_convValuePlanes.Contains(value) || !_bf16Planes.TryGetValue(value, out var plane))
        {
            return 0;
        }

        var r = plane.Ref;
        if (v.Buffer != r.Buffer || v.ByteOffset != r.ByteOffset || !v.Strides.SequenceEqual(r.Strides) || !v.Shape.SequenceEqual(r.Shape))
        {
            throw new InvalidOperationException($"GatedDeltaRule {delta.Output.Name}: its conv stores v as bf16, but the rule reads another view of it.");
        }

        plane.Read = true;
        return plane.MinRows;
    }
}
