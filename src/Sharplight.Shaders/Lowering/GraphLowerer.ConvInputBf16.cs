using System.Globalization;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Causal convs whose input x a weight matmul stores as bf16 at prefill sizes (#1305, <see cref="GemmOutputBf16MinRows"/>), by conv
    /// node: the matmul output (the <see cref="_bf16Planes"/> entry) the conv's kernels load so (<see cref="ConvInputBf16"/>).
    /// </summary>
    private readonly Dictionary<Node, Value> _convInputPlanes = [];

    /// <summary>
    /// The causal conv1d that is the only reader of matmul output <paramref name="y"/>, reading it as its input x (the value itself, no view,
    /// in no other operand), when the conv input may be stored as bf16: under <see cref="MatrixPrecision.Reduced"/> (x feeds the
    /// conv state and, in a gated DeltaNet layer, the recurrent state, which the other precisions keep as accurate as the writer), or when
    /// the writer is the hand-written FP8 GEMM (<paramref name="fp8"/>, #1914) under every precision but <see cref="MatrixPrecision.Full"/>
    /// (<see cref="Fp8OutputBf16Allowed"/>: its E4M3 product already rounds x more than bf16 does), or as
    /// <see cref="PerformanceOptions.Bf16ProjectionOutputs"/> forces (<see cref="ProjectionOutputsBf16"/>); null otherwise.
    /// </summary>
    private Node? ConvInputReader(Value y, bool fp8)
    {
        if (!DiagnosticSwitches.ConvInputBf16 || !ProjectionOutputsBf16(fp8) || y.Shape.Rank != 2)
        {
            return null;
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

                if (reader is not null || input != y)
                {
                    return null;
                }

                reader = node;
            }
        }

        return reader is { Op.Name: "CausalConv1d" } conv && conv.Inputs[0] == y && conv.Outputs.Length == 1 && !_convInputPlanes.ContainsKey(conv)
            ? conv : null;
    }

    /// <summary>
    /// The macros with which conv <paramref name="conv"/> loads its input <paramref name="x"/> as bf16 from a step size on (<c>X16_MIN</c> in
    /// recurrent.slang <c>x_load</c>; empty: f32), when its matmul stores it so (<see cref="GemmOutputBf16MinRows"/>): element (t, c) is
    /// the 16-bit word t C + c of x's bytes. Marks the plane read. Throws when the conv would read the plane through another layout (a
    /// planning error: it would load bf16 bytes as f32).
    /// </summary>
    private Dictionary<string, string> ConvInputBf16(Node conv, TensorRef x)
    {
        if (!_convInputPlanes.TryGetValue(conv, out var value) || !_bf16Planes.TryGetValue(value, out var plane))
        {
            return [];
        }

        var r = plane.Ref;
        if (x.Buffer != r.Buffer || x.ByteOffset != r.ByteOffset || x.Type != DataType.F32 || x.Rank != 2 || !x.IsDense
            || !x.Shape.SequenceEqual(r.Shape) || x.Strides[0] != x.Shape[1])
        {
            throw new InvalidOperationException($"CausalConv1d {conv.Output.Name}: its matmul stores x as bf16, but the conv reads another view of it.");
        }

        plane.Read = true;
        return new Dictionary<string, string> { ["X16_MIN"] = plane.MinRows.ToString(CultureInfo.InvariantCulture) };
    }
}
