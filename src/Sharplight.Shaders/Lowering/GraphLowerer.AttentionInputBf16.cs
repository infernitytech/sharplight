using System.Globalization;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>The fused elementwise units by their nodes (<see cref="IndexNormHeadUnits"/>).</summary>
    private readonly Dictionary<Node, LoweringUnit> _fusedUnitOf = [];

    /// <summary>
    /// The readers of FP8, NVFP4 (#1963, the FP4 GEMM) or (#1558, the hand-written f16 GEMM) bf16 matmul output <paramref name="y"/> when all of them can load it as a bf16 plane (#1373, <see cref="GemmOutputBf16MinRows"/>):
    /// the merged q / k norm + rope + cache write launches of attention layers (<see cref="_ropeQkv"/>, <c>rope_qkv</c> <c>Q16_MIN</c> / <c>K16_MIN</c> /
    /// <c>V16_MIN</c>) reading a view of it as their query, key or value rows (by their key cache write node), and plain fused elementwise
    /// groups (no row norm, matmul or conv head; <c>LowerElementwise</c>'s last form) reading views of it (by their reading nodes): a gated
    /// attention layer's q / k / v projections (Qwen3.5 / 3.8: the query rows interleave the output gate, which the gate's Sigmoid · Mul reads).
    /// Null when another reader (or a segment output) sees it, or no such launch does. CUDA only (the merged launch is); under
    /// <see cref="MatrixPrecision.Reduced"/> or, for the hand-written FP8 GEMM (<paramref name="fp8"/>, #1914), every precision but
    /// <see cref="MatrixPrecision.Full"/>, as for the FP4 GEMM (<paramref name="fp4"/>, #1963; <see cref="ProjectionOutputsBf16"/>), unless <c>SHARPLIGHT_QKV_OUT_BF16</c> says otherwise (the
    /// attention's q / k / v then enter with 8 significant bits, the KV cache with them).
    /// </summary>
    private HashSet<Node>? AttentionInputBf16Readers(Value y, bool fp8, bool fp4 = false)
    {
        if (_ropeQkv.Count == 0 || !(DiagnosticSwitches.QkvOutputBf16 ?? ProjectionOutputsBf16(fp8, fp4))
            || !_compiler.CompilesCuda(_opt.Target))
        {
            return null;
        }

        // The rows each merged launch reads, by the node that reads them there.
        var ropeReads = new Dictionary<Node, (Value X, Node KeyWrite)>();
        foreach (var (keyWrite, (queryRope, valueWrite)) in _ropeQkv)
        {
            var keyRope = _absorbedRope[keyWrite.Inputs[1]];
            var queryNorm = _absorbedNorms.GetValueOrDefault(queryRope.Inputs[0]);
            var keyNorm = _absorbedNorms.GetValueOrDefault(keyRope.Inputs[0]);
            ropeReads[queryNorm ?? queryRope] = (queryNorm?.Inputs[0] ?? queryRope.Inputs[0], keyWrite);
            ropeReads[keyNorm ?? keyRope] = (keyNorm?.Inputs[0] ?? keyRope.Inputs[0], keyWrite);
            var valueNorm = _absorbedNorms.GetValueOrDefault(valueWrite.Inputs[1]);
            ropeReads[valueNorm ?? valueWrite] = (valueNorm?.Inputs[0] ?? valueWrite.Inputs[1], keyWrite);
        }

        var readers = new HashSet<Node>();
        foreach (var node in _seg.Nodes)
        {
            for (int i = 0; i < node.Inputs.Length; i++)
            {
                var input = node.Inputs[i];
                if (RootOf(input) != y)
                {
                    continue;
                }

                if (node.Op.Category == OpCategory.View)
                {
                    // A view's readers are the value's readers too; a view that leaves the segment is not.
                    if (_segmentOutputs.Contains(node.Output))
                    {
                        return null;
                    }

                    continue;
                }

                if (ropeReads.TryGetValue(node, out var read) && read.X == input && RopeRowsOf(input))
                {
                    readers.Add(read.KeyWrite);
                }
                else if (_fusedUnitOf.TryGetValue(node, out var unit) && PlainElementwiseUnit(unit))
                {
                    readers.Add(node);
                }
                else
                {
                    return null;
                }
            }
        }

        return readers.Count > 0 && readers.Any(_ropeQkv.ContainsKey) ? readers : null;
    }

    /// <summary>True when <paramref name="x"/> has the [T, heads, D] rows <c>rope_qkv</c> reads (its own layout checks follow at lowering).</summary>
    private static bool RopeRowsOf(Value x) => x.Shape.Rank == 3 && x.Type == DataType.F32 && x.Shape[0].IsSymbolic;

    /// <summary>
    /// True when fused unit <paramref name="unit"/> lowers as a plain generated elementwise kernel (<c>LowerElementwise</c> without a
    /// row norm), the form that loads bf16 planes (<see cref="ElementwiseBf16Loads"/>).
    /// </summary>
    private static bool PlainElementwiseUnit(LoweringUnit unit)
        => unit is { Fused: not null, NormHead: null, NormTail: null, Dual: null, ExpertSum: null, ConvHead: null, MatMulHead: null, Halves: null }
           && (unit.Gathers is null || unit.Gathers.Count == 0);

    /// <summary>
    /// The <c>rope_qkv</c> macro (<paramref name="macro"/>) of its rows <paramref name="x"/> (value <paramref name="value"/>) read by
    /// key cache write <paramref name="keyWrite"/>'s launch: the step rows from which they are a bf16 plane (<see cref="AttentionInputBf16Readers"/>),
    /// none when they are not one. Marks the plane read; throws when the rows are another view of it (a planning error).
    /// </summary>
    private (string, object)[] RopeQkvBf16Macro(string macro, Value value, TensorRef x, Node keyWrite)
    {
        if (!_bf16Planes.TryGetValue(RootOf(value), out var plane) || plane.Readers is not { } readers)
        {
            return [];
        }

        var r = plane.Ref;
        if (x.Buffer != r.Buffer || x.ByteOffset != r.ByteOffset || x.Type != DataType.F32 || x.Symbol != r.Symbol
            || x.Shape[0] != r.Shape[0])
        {
            throw new InvalidOperationException($"rope_qkv of {keyWrite.Output.Name}: its {macro} rows are a bf16 plane, read through another view.");
        }

        readers.Remove(keyWrite);
        plane.Read = true;
        return [(macro, plane.MinRows)];
    }

    /// <summary>
    /// The custom loads (<c>EmitElementwiseKernel</c> <c>loads</c>) of a plain elementwise group's <paramref name="inputs"/> that are bf16
    /// planes (<see cref="AttentionInputBf16Readers"/>; <paramref name="values"/>: the value of each input), read by <paramref name="group"/>
    /// over <paramref name="shape"/>: from the plane's step rows on (p.n counts the elements of a step) the 16-bit word of the element, the
    /// plane holding element e of its tensor as the word e of its bytes. Marks the planes read. <paramref name="rowLength"/>: the group in
    /// its row form (#1148), where p.rows counts rows of that many elements instead.
    /// </summary>
    private Dictionary<int, string?> ElementwiseBf16Loads(List<Node> group, List<TensorRef> inputs, Dictionary<Value, int> values, long[] shape,
        long? rowLength = null)
    {
        var loads = new Dictionary<int, string?>();
        if (_bf16Planes.Count == 0 || shape.Length == 0)
        {
            return loads;
        }

        foreach (var (value, i) in values)
        {
            if (!_bf16Planes.TryGetValue(RootOf(value), out var plane) || plane.Readers is not { } readers)
            {
                continue;
            }

            var x = inputs[i];
            var r = plane.Ref;
            long offset = x.ByteOffset - r.ByteOffset;
            if (x.Buffer != r.Buffer || x.Type != DataType.F32 || offset < 0 || offset % 4 != 0 || x.Symbol != r.Symbol
                || x.Rank != shape.Length || x.Shape[0] != r.Shape[0])
            {
                throw new InvalidOperationException($"{value.Name}: a bf16 plane read by an elementwise group through another view.");
            }

            long inner = shape.Skip(1).Aggregate(1L, (a, d) => a * d);
            // The input's pointer is its f32 element offset / 4 into the plane: the 16-bit words start that many elements before.
            string word = $"(((uint16_t*)p.in{i}) - {(offset / 4).ToString(CultureInfo.InvariantCulture)})[{ElementwiseCodegen.Offset(x, shape)}]";
            string count = rowLength is { } length ? $"p.rows >= {(plane.MinRows * inner / length).ToString(CultureInfo.InvariantCulture)}u"
                : $"p.n >= {(plane.MinRows * inner).ToString(CultureInfo.InvariantCulture)}u";
            loads[i] = $"({count} ? bf2f({word}) : {ElementwiseCodegen.Load(x, i, shape)})";
            readers.ExceptWith(group);
            plane.Read = true;
        }

        return loads;
    }
}
