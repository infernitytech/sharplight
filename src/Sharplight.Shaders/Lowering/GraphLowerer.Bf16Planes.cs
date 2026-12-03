using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>The fused elementwise units that compute a row norm of their input in the same kernel, by norm node (<see cref="LoweringUnit.NormHead"/>).</summary>
    private readonly Dictionary<Node, LoweringUnit> _normHeadUnits = [];

    /// <summary>
    /// f32 values whose writers store them as bf16 (element e as the 16-bit word e of the value's bytes) for steps of <c>MinRows</c>
    /// rows or more (#1229), with the tensor they were written as, its rows per step row, and whether the reading row norm loads them so
    /// (<see cref="Bf16NormInputs"/>). Checked after lowering: a plane nobody reads as bf16 is a planning error.
    /// </summary>
    private readonly Dictionary<Value, Bf16Plane> _bf16Planes = [];

    /// <summary>A value stored as bf16 at prefill sizes (see <see cref="_bf16Planes"/>).</summary>
    private sealed class Bf16Plane
    {
        public required TensorRef Ref { get; init; }

        public required long MinRows { get; init; }

        public bool Read { get; set; }
    }

    /// <summary>Notes the units with a head norm (called once the units are formed).</summary>
    private void IndexNormHeadUnits(List<LoweringUnit> units)
    {
        foreach (var unit in units)
        {
            if (unit.NormHead is { } norm)
            {
                _normHeadUnits[norm] = unit;
            }
        }
    }

    /// <summary>
    /// The first step (in rows) from which gated delta rule <paramref name="delta"/> stores its output <paramref name="o"/> as bf16
    /// (#1229; 0: never): when the output's only reader is a row norm fused at the head of an elementwise group (the gated output norm
    /// <c>RmsNorm+fused[Silu,Mul]</c>), and the group's output is read only by fp8 GEMMs, so that the norm writes their E4M3 rows (3
    /// mantissa bits; bf16 inputs move single codes at rounding boundaries) from <see cref="NormCopyPrefillMinRows"/> rows on. Every
    /// writer of the output (the chunked state passes and the token-by-token kernel of short runs) then stores bf16 from that step on
    /// (<c>O16_MIN</c>), and the norm loads it so (<see cref="Bf16NormInputs"/>). Under every matrix precision: the reader is the E4M3
    /// copy anyway. <c>SHARPLIGHT_DELTA_OUT_BF16=0</c> disables it.
    /// </summary>
    private long DeltaOutputBf16MinRows(Node delta, TensorRef o)
    {
        var y = delta.Output;
        if (!DiagnosticSwitches.DeltaOutputBf16 || !DiagnosticSwitches.NormGroupedCopy || !_opt.Has(DeviceFeatures.SubgroupOps) || _opt.SubgroupSize != 32
            || o.Type != DataType.F32 || !o.IsDense || o.Buffer != _arena || o.Rank != 3 || _segmentOutputs.Contains(y) || _opt.MatMulInputStatistics is not null)
        {
            return 0;
        }

        Node? reader = null;
        foreach (var node in _seg.Nodes)
        {
            foreach (var input in node.Inputs)
            {
                if (RootOf(input) != y)
                {
                    continue;
                }

                // One reader, of the value itself (no views).
                if (reader is not null || input != y)
                {
                    return 0;
                }

                reader = node;
            }
        }

        if (reader is not { Op.Name: "RmsNorm" } norm || norm.Inputs[0] != y || !_normHeadUnits.TryGetValue(norm, out var unit)
            || unit.FusedOutputs is not [var gated] || gated.Type != DataType.F32 || unit.ExpertSum is not null)
        {
            return 0;
        }

        // The norm's E4M3 rows: its rows read directly, or several of them as one reader row through reshapes (AddFp8CopyOutput).
        long k = o.Shape[2];
        bool fp8 = k % 128 == 0
                   && (PrefillCopyCode(gated, k)?.Code == ActivationCode.Fp8
                       || (PrefillCopyCode(gated, k, throughReshapes: true) is { Code: ActivationCode.Fp8 } grouped && grouped.ReaderK % 128 == 0));
        if (!fp8)
        {
            return 0;
        }

        long minRows = NormCopyPrefillMinRows;
        _bf16Planes[y] = new Bf16Plane { Ref = o, MinRows = minRows };
        return minRows;
    }

    /// <summary>
    /// The inputs (by index, <paramref name="inputIndex"/>) of a row norm launch over <paramref name="shape"/> that hold a bf16 plane at
    /// prefill sizes (<see cref="_bf16Planes"/>), with the norm row count from which they do; marks those planes read.
    /// </summary>
    private Dictionary<int, long> Bf16NormInputs(Dictionary<Value, int> inputIndex, List<TensorRef> inputs, long[] shape)
    {
        var found = new Dictionary<int, long>();
        if (_bf16Planes.Count == 0 || shape.Length == 0 || shape[^1] == 0)
        {
            return found;
        }

        foreach (var (value, i) in inputIndex)
        {
            if (!_bf16Planes.TryGetValue(value, out var plane))
            {
                continue;
            }

            var input = inputs[i];
            var r = plane.Ref;
            if (input.Buffer != r.Buffer || input.ByteOffset != r.ByteOffset || input.Type != DataType.F32 || !input.IsDense
                || !input.Shape.SequenceEqual(shape) || !r.Shape.SequenceEqual(shape))
            {
                continue;
            }

            // p.rows counts norm rows: a step row of the plane's writer holds Shape[1..] values.
            long perStepRow = r.Shape.Skip(1).Aggregate(1L, (a, d) => a * d) / shape[^1];
            found[i] = plane.MinRows * perStepRow;
            plane.Read = true;
        }

        return found;
    }

    /// <summary>Throws when a value was stored as bf16 but no reader loaded it so (a planning error: the reader would see garbage).</summary>
    private void CheckBf16Planes()
    {
        foreach (var (value, plane) in _bf16Planes)
        {
            if (!plane.Read)
            {
                throw new InvalidOperationException($"{value.Name}: its writer stores bf16 at prefill sizes, but no row norm reads it so.");
            }
        }
    }
}
