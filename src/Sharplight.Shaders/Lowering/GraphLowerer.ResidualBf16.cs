using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// A bf16 residual stream at prompt sizes (#1483, option 2 of #1149). With the residual add in the producing GEMM's store (#1149,
/// <see cref="FoldResidualMatMuls"/>) a transformer block's residual moves through the GEMM store (read and written) and the row norm
/// (read); stored as bf16 (an <see cref="_bf16Planes"/> plane: element e as the 16-bit word e of the value's bytes) each of those moves half
/// the bytes. A precision change — the hidden state between sublayers keeps 8 mantissa bits, as vLLM's bf16 residual — on by default since
/// #1944 per store: the FP8 / NVFP4 residual stores under <see cref="MatrixPrecision.Strict"/>, <see cref="MatrixPrecision.Fast"/> and
/// <see cref="MatrixPrecision.Reduced"/>, the f16 / bf16-weight store only under Fast and Reduced (under Strict a dense BF16 model keeps the
/// f32 stream and its float32 accuracy: #1483 measured 10-19x the KL to Full with bf16 there); never under <see cref="MatrixPrecision.Full"/>
/// or for batch-invariant loads (<c>SHARPLIGHT_RESIDUAL_BF16=0</c> / <c>=1</c> forces it off / on for every store). Readers load a plane as
/// bf16 whatever wrote it, so the decision is per residual sum. docs/benchmarks/1483.md and docs/benchmarks/1944.md have its perplexity and
/// step time.
/// </summary>
internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Whether the residual sum a store with <paramref name="quantizedWeights"/> (FP8 / NVFP4) or f16 / bf16 weights writes may be a bf16 plane:
    /// for quantized weights unless <see cref="MatrixPrecision.Full"/> (#1944: wikitext-2 PPL within noise on Qwen3-8B-FP4 and -FP8, as #1483
    /// found on FP8 models), for f16 / bf16 weights only under <see cref="MatrixPrecision.Fast"/> / <see cref="MatrixPrecision.Reduced"/>
    /// (<see cref="MatrixPrecision.Strict"/> promises float32 accuracy for dense BF16 models; #1483: KL to Full 4-6e-6 -> 6-8e-5 with bf16);
    /// <see cref="PerformanceOptions.Bf16ResidualStream"/> forces it for a load (#1966), <c>SHARPLIGHT_RESIDUAL_BF16</c> for the process.
    /// <paramref name="smallMatrix"/>: the store is Metal's <c>gemm_sg</c> on tensor operations (#2427), where the stream is opt-in under
    /// every precision — Apple M6, Qwen3-4B (MLX 4-bit): the norm launches of a 2,048-row pass 16.0 -> 10.1 ms of 947, pp2048 +0.9 %, the
    /// residual stores themselves unchanged; KL to the f32 stream 1.1e-4, wikitext-2 PPL 13.695 -> 13.700 (docs/benchmarks/2427.md).
    /// </summary>
    private bool ResidualBf16Stream(bool quantizedWeights, bool smallMatrix = false)
        => DiagnosticSwitches.ResidualBf16 ?? _opt.Compile.Performance.Bf16ResidualStream ?? (!smallMatrix && _opt.Compile.MatrixPrecision switch
        {
            MatrixPrecision.Full => false,
            MatrixPrecision.Strict => quantizedWeights,
            _ => true,
        });

    /// <summary>
    /// The residual stores of Metal's <c>gemm_sg</c> on tensor operations (#2318) noted while their matmul is lowered, by matmul: the residual
    /// Add and the first row count from which the launches before the GEMM (matvecs, the two-tile few-row MMA) leave every step to it (#2427,
    /// <see cref="SmallMatrixResidualBf16"/>).
    /// </summary>
    private readonly Dictionary<Node, (MatMulEpilogue Residual, long Floor)> _smallResidualStores = [];

    /// <summary>
    /// The first step (in rows) from which the residual store of matmul <paramref name="p"/> writes the residual Add <paramref name="residual"/>'s
    /// output <paramref name="y"/> as bf16 (0: never), registering the plane: the store serves every step from <paramref name="storeMin"/> rows
    /// (its caller's launches; the others leave the Add to the norm, which then writes f32), and every reader of the output loads it as bf16
    /// from there: the fused row norm of its own group (the stored form, <see cref="LowerElementwise"/>) and the next residual group, whose
    /// GEMM store reads it (<see cref="ResidualBf16ReadRows"/>) or whose norm adds it (<see cref="Bf16NormInputs"/>). <paramref name="readRows"/>
    /// is the store's own residual input's (<see cref="ResidualBf16ReadRows"/>): y and the input overlap only with the same rows.
    /// <paramref name="quantizedWeights"/>: the store is an FP8 / NVFP4 GEMM's (<see cref="ResidualBf16Stream"/>).
    /// </summary>
    private long ResidualBf16MinRows(MatMulPlan p, MatMulEpilogue residual, TensorRef y, TensorRef res, long readRows, long storeMin, bool quantizedWeights,
        bool smallMatrix = false)
    {
        var sum = residual.Output;
        // Batch-invariant serving (#1472): no bf16 store that only steps from storeMin rows take.
        if (!ResidualBf16Stream(quantizedWeights, smallMatrix) || _opt.Compile.BatchInvariant || _opt.MatMulInputStatistics is not null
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
