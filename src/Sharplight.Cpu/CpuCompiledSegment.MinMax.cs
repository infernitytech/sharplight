using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Cpu;

// Whole-tensor max / min reductions (#1714): one parallel MinMaxOp, for a max and a min of the same tensor together.
internal sealed unsafe partial class CpuCompiledSegment
{
    /// <summary>
    /// Lowers a <c>Reduce</c> max or min over every axis of a dense f32 tensor as a <see cref="MinMaxOp"/>, together with a not yet lowered
    /// reduction of the other kind over the same tensor in this segment (DynamicQuantizeLinear's pair); false for other reductions.
    /// </summary>
    private bool TryLowerMinMax(Node n)
    {
        if (DiagnosticSwitches.NoFusion || WholeMinMax(n) is not { } mode)
        {
            return false;
        }

        var x = RefF32(n.Inputs[0]);
        if (!x.IsDense)
        {
            return false;
        }

        Node? other = null;
        if (_consumers.TryGetValue(n.Inputs[0], out var readers))
        {
            other = readers.FirstOrDefault(r => r != n && !_absorbed.Contains(r) && !_refs.ContainsKey(r.Outputs[0]) && WholeMinMax(r) is { } m && m != mode);
        }

        var y = NewDense(n.Output);
        _refs[n.Output] = y;
        TRef? z = null;
        if (other is not null)
        {
            z = NewDense(other.Output);
            _refs[other.Output] = z;
            _absorbed.Add(other);
        }

        var (max, min) = mode == "max" ? (y, z) : (z, y);
        AddStep(new MinMaxOp(x, max, min), Touched(x, y, z));
        return true;
    }

    /// <summary>"max" or "min" for a <c>Reduce</c> of that mode over every axis of an f32 tensor to one value, else null.</summary>
    private static string? WholeMinMax(Node n)
    {
        if (n.Op.Name != "Reduce" || n.Inputs.Length != 1 || n.Outputs.Length != 1 || n.Inputs[0].Type != DataType.F32 || n.Output.Type != DataType.F32
            || n.Attributes.Get("mode", "sum") is not ("max" or "min") || !Graph.Optimization.GraphFacts.IsFullyStatic(n.Output.Shape) || n.Output.Shape.Elements() != 1)
        {
            return null;
        }

        int rank = n.Inputs[0].Rank;
        var axes = n.Attributes.Get<long[]>("axes").Select(a => a < 0 ? a + rank : a).Distinct().Count();
        return axes == rank ? n.Attributes.Get("mode", "sum") : null;
    }
}
