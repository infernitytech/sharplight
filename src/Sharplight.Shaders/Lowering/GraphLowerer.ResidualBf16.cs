using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// A bf16 residual stream at prompt sizes (#1483, option 2 of #1149). With the residual add in the producing GEMM's store (#1149,
/// <see cref="FoldResidualMatMuls"/>) a transformer block's residual moves through the GEMM store (read and written) and the row norm
/// (read); stored as bf16 (an <see cref="_bf16Planes"/> plane: element e as the 16-bit word e of the value's bytes) each of those moves half
/// the bytes. A precision change — the hidden state between sublayers keeps 8 mantissa bits, as vLLM's bf16 residual — on by default since
/// #1944 except under <see cref="MatrixPrecision.Full"/> (<c>SHARPLIGHT_RESIDUAL_BF16=0</c> / <c>=1</c> forces it off / on);
/// docs/benchmarks/1483.md and docs/benchmarks/1944.md have its perplexity and step time.
/// </summary>
internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Whether residual sums may be bf16 planes (#1944: wikitext-2 PPL within noise on Qwen3-8B-FP4 and -FP8, as #1483 found on bf16 and
    /// FP8 models): unless <see cref="MatrixPrecision.Full"/>, <c>SHARPLIGHT_RESIDUAL_BF16</c> overrides.
    /// </summary>
    private bool ResidualBf16Stream => DiagnosticSwitches.ResidualBf16 ?? _opt.Compile.MatrixPrecision != MatrixPrecision.Full;

    /// <summary>
    /// The first step (in rows) from which the residual store of matmul <paramref name="p"/> writes the residual Add <paramref name="residual"/>'s
    /// output <paramref name="y"/> as bf16 (0: never), registering the plane: the store serves every step from <paramref name="storeMin"/> rows
    /// (its caller's launches; the others leave the Add to the norm, which then writes f32), and every reader of the output loads it as bf16
    /// from there: the fused row norm of its own group (the stored form, <see cref="LowerElementwise"/>) and the next residual group, whose
    /// GEMM store reads it (<see cref="ResidualBf16ReadRows"/>) or whose norm adds it (<see cref="Bf16NormInputs"/>). <paramref name="readRows"/>
    /// is the store's own residual input's (<see cref="ResidualBf16ReadRows"/>): y and the input overlap only with the same rows.
    /// </summary>
    private long ResidualBf16MinRows(MatMulPlan p, MatMulEpilogue residual, TensorRef y, TensorRef res, long readRows, long storeMin)
    {
        var sum = residual.Output;
        // Batch-invariant serving (#1472): no bf16 store that only steps from storeMin rows take.
        if (!ResidualBf16Stream || _opt.Compile.BatchInvariant || _opt.MatMulInputStatistics is not null
            || y.Type != DataType.F32 || !y.IsDense || y.Rank != 2 || y.Buffer != _arena || p.N % 2 != 0 || _segmentOutputs.Contains(sum) || _bf16Planes.ContainsKey(sum)
            || storeMin > p.X.Shape[0] * p.RowsPerLead || (Range(res).Overlaps(Range(y)) && readRows != storeMin)
            || ResidualBf16Readers(sum) is not { } readers)
        {
            return 0;
        }

        _bf16Planes[sum] = new Bf16Plane { Ref = y, MinRows = storeMin, Readers = readers };
        return storeMin;
    }

    /// <summary>
    /// The readers of residual sum <paramref name="sum"/> when each can load it as bf16, else null: the row norm fused after its own Add, and the
    /// Adds of residual groups (one Add with a row norm after it) that read it whole as an operand of their own shape.
    /// </summary>
    private HashSet<Node>? ResidualBf16Readers(Value sum)
    {
        if (sum.Producer is not { } add || !_fusedUnitOf.TryGetValue(add, out var own) || !ResidualBf16Group(own) || own.Fused![0] != add)
        {
            return null;
        }

        var readers = new HashSet<Node>();
        foreach (var node in _seg.Nodes)
        {
            foreach (var input in node.Inputs)
            {
                if (RootOf(input) != sum)
                {
                    continue;
                }

                bool ownNorm = node == own.NormTail && node.Inputs[0] == sum && node.Inputs.Skip(1).All(i => i != sum);
                bool nextAdd = input == sum && node.Op.Name == "Add" && node.Inputs[0] != node.Inputs[1] && node.Output.Shape.Equals(sum.Shape)
                               && _fusedUnitOf.TryGetValue(node, out var next) && next != own && ResidualBf16Group(next);
                if (!ownNorm && !nextAdd)
                {
                    return null;
                }

                readers.Add(node);
            }
        }

        return readers.Count == 0 ? null : readers;
    }

    /// <summary>A unit of one Add with a row norm after it and nothing else (the residual groups of <see cref="FoldResidualMatMuls"/>).</summary>
    private static bool ResidualBf16Group(LoweringUnit unit)
        => unit is { Fused: [{ Op.Name: "Add" }], NormTail: not null, NormHead: null, Dual: null, Gathers: null, Absorbed: null, ConvHead: null, ExpertSum: null,
            Halves: null };

    /// <summary>
    /// The first step (in rows) from which the residual input <paramref name="res"/> of residual Add <paramref name="add"/> (of matmul
    /// <paramref name="matmul"/>) is a bf16 plane (<see cref="ResidualBf16MinRows"/>), 0 when it is f32; notes the Add as a bf16 reader.
    /// </summary>
    private long ResidualBf16ReadRows(Node add, Node matmul, TensorRef res)
    {
        var value = ResidualInput(add, matmul);
        if (!_bf16Planes.TryGetValue(value, out var plane) || plane.Readers is not { } readers || !readers.Contains(add)
            || plane.Ref.Buffer != res.Buffer || plane.Ref.ByteOffset != res.ByteOffset)
        {
            return 0;
        }

        readers.Remove(add);
        plane.Read = true;
        return plane.MinRows;
    }

    /// <summary>
    /// Notes the nodes of a row norm launch (<paramref name="nodes"/>) as bf16 readers of the planes its inputs <paramref name="found"/> (by
    /// index, <see cref="Bf16NormInputs"/>) load.
    /// </summary>
    private void NoteBf16NormReaders(IEnumerable<Node> nodes, Dictionary<Value, int> inputIndex, IReadOnlyDictionary<int, long> found)
    {
        foreach (var (value, i) in inputIndex)
        {
            if (found.ContainsKey(i) && _bf16Planes.TryGetValue(value, out var plane) && plane.Readers is { } readers)
            {
                foreach (var node in nodes.Where(n => n.Inputs.Contains(value)))
                {
                    readers.Remove(node);
                }
            }
        }
    }
}
