using System.Globalization;
using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// The residual add of a fused <c>[Add]+RmsNorm</c> in the producing GEMM's store (#1149). A transformer block's sublayer output (the o / out /
/// down projection) is added to the f32 residual stream and normalized for the next sublayer in one row-norm launch, which reads the residual
/// and the product and writes the residual: three f32 planes plus the next GEMMs' copy. With the add in the GEMM's store (residual + product,
/// the same f32 add) the norm reads one plane and writes only the copy; the GEMM reads the residual instead of nothing, so a step moves one
/// f32 plane less per residual add, with the same results bit for bit.
/// </summary>
internal sealed partial class GraphLowerer
{
    /// <summary>
    /// A fused group of one Add with a row norm after it (<see cref="LoweringUnit.NormTail"/>) whose Add sums a weight MatMul's f32 output
    /// (read nowhere else) and an f32 tensor of the output's shape (the residual stream) takes the matmul as its
    /// <see cref="LoweringUnit.MatMulHead"/>: <see cref="LowerResidualMatMul"/> runs it at the group's place and lets the hand-written f16 or
    /// FP8 GEMM add the residual in its store. Only on devices with those GEMMs (CUDA) and for weights they read (f16 / bf16, block-scaled
    /// E4M3, NVFP4 on the FP4 GEMM), and on Metal's tensor operations for every weight <c>gemm_sg</c> stages (#2318,
    /// <see cref="UseResidualSmallGemm"/>); no unit between the matmul and the group may write state. <c>SHARPLIGHT_RESIDUAL_GEMM=0</c>
    /// disables it.
    /// </summary>
    private void FoldResidualMatMuls(List<LoweringUnit> units, Dictionary<Value, List<Node>> consumers)
    {
        var position = new Dictionary<Node, int>();
        for (int i = 0; i < units.Count; i++)
        {
            if (units[i].Node is { Op.Name: "MatMul" } matmul && units[i].Fused is null && units[i].BiasAdd is null && units[i].Absorbed is null
                && units[i].Halves is null && units[i].Gathers is null)
            {
                position[matmul] = i;
            }
        }

        var removed = new HashSet<LoweringUnit>();
        for (int j = 0; j < units.Count; j++)
        {
            var unit = units[j];
            if (unit is not { Fused: [{ Op.Name: "Add" } add], NormTail: not null, NormHead: null, Dual: null, Gathers: null, Absorbed: null, ConvHead: null,
                    MatMulHead: null, ExpertSum: null, Halves: null }
                || add.Inputs[0] == add.Inputs[1])
            {
                continue;
            }

            var matmul = add.Inputs.Select(v => v.Producer).OfType<Node>().FirstOrDefault(p => p.Op.Name == "MatMul" && position.ContainsKey(p));
            if (matmul is null || !ResidualStoreWeight(matmul, matmul.Inputs[1]))
            {
                continue;
            }

            var product = matmul.Output;
            var residual = ResidualInput(add, matmul);
            if (product.Type != DataType.F32 || residual.Type != DataType.F32 || add.Output.Type != DataType.F32 || !residual.Shape.Equals(product.Shape)
                || !add.Output.Shape.Equals(product.Shape) || _segmentOutputs.Contains(product) || consumers[product].Any(c => c != add))
            {
                continue;
            }

            int at = position[matmul];
            if (at > j || removed.Contains(units[at]) || units.Skip(at + 1).Take(j - at - 1).Any(u => u.Nodes.Any(n => !n.Writes.IsEmpty)))
            {
                continue;
            }

            unit.MatMulHead = matmul;
            removed.Add(units[at]);
        }

        units.RemoveAll(removed.Contains);
    }

    /// <summary>
    /// True when a weight of this type and shape may run on a GEMM that adds residual rows in its store: f16 / bf16 matrices with the
    /// hand-written f16 GEMM, block-scaled E4M3 ones with the hand-written FP8 GEMM, NVFP4 ones with the FP4 GEMM (#1554), and on Metal's
    /// tensor operations every matrix <paramref name="matmul"/> may run on <c>gemm_sg</c> (#2318).
    /// <see cref="LowerMatMul"/> decides per matmul (<see cref="UseResidualF16Gemm"/>, <see cref="UseResidualFp8Gemm"/>,
    /// <see cref="UseResidualFp4Gemm"/>, <see cref="UseResidualSmallGemm"/>).
    /// </summary>
    private bool ResidualStoreWeight(Node matmul, Value w)
    {
        if (w.Kind != ValueKind.Weight || w.Shape.Rank != 2 || w.Shape.Dims.Any(d => d.IsSymbolic))
        {
            return false;
        }

        var type = ReaderWeightType(w);
        if (SmallMatrixResidualDevice && !CoopUsable(matmul, type, w.Shape[1].Fixed) && SmallMatrixGemmUsable(matmul, type, w.Shape[1].Fixed))
        {
            return true;
        }

        return ((type == DataType.F16 || type == DataType.BF16) && NativeGemmF16)
               || ((type == DataType.F8E4M3_B128 || type == ShaderTypes.F8E4M3_B128R || type == ShaderTypes.F8E4M3_B128G) && NativeGemmFp8)
               || UsesNativeFp4(w.Weight, type);
    }

    /// <summary>
    /// True on devices whose <c>gemm_sg</c> applies a store epilogue (Metal 4 tensor operations, form 2: <see cref="SmallMatrixEpilogue"/>)
    /// unless <c>SHARPLIGHT_SG_RESIDUAL=0</c> (#2318).
    /// </summary>
    private bool SmallMatrixResidualDevice
        => DiagnosticSwitches.SmallMatrixResidual && DiagnosticSwitches.SmallMatrixEpilogue && TensorOpsGemm && DiagnosticSwitches.TensorOpsGemmForm == 2;

    /// <summary>
    /// True when matmul <paramref name="p"/> runs on <c>gemm_sg</c> (tensor operations, any weight format it stages) and its unsplit store
    /// adds the residual Add <paramref name="epilogue"/> (<c>MM_EPI</c>, #2318), as its split-K reduction does; the few-row launches below
    /// the GEMM keep the norm's add, as do the rows of an int-dot matvec (#2701: K-quants, Q8_0). Apple M6, Qwen3-1.7B (MLX 4-bit) at 2,048 rows: the <c>[Add]+RmsNorm</c> launch moves 58.8 MB per
    /// layer half at the GPU's ~130 GB/s, the norm of the stored sum 25.2 MB (docs/benchmarks/2318.md).
    /// </summary>
    private bool UseResidualSmallGemm(MatMulPlan p, MatMulEpilogue epilogue)
        => SmallMatrixResidualDevice && p.SmallMatrix && !p.SplitHalf && !_multiGemmOf.ContainsKey(p.Node) && ResidualRowsDense(p, epilogue);

    /// <summary>The operand of residual Add <paramref name="add"/> that is not <paramref name="matmul"/>'s product.</summary>
    private static Value ResidualInput(Node add, Node matmul) => add.Inputs[add.Inputs[0] == matmul.Output ? 1 : 0];

    /// <summary>
    /// True when the residual Add <paramref name="epilogue"/> of matmul <paramref name="p"/> can be stored by a GEMM: dense f32 residual rows
    /// and output rows of the product's width, one activation row per output row.
    /// </summary>
    private bool ResidualRowsDense(MatMulPlan p, MatMulEpilogue epilogue)
    {
        if (epilogue.Group is not [{ Op.Name: "Add" } add] || add.Output != epilogue.Output || p.RowsPerLead != 1 || !p.Y.IsDense
            || p.Macros.GetValueOrDefault("Y_STRIDE") != p.N.ToString(CultureInfo.InvariantCulture) || _slotSums.ContainsKey(ResidualInput(add, p.Node)))
        {
            return false;
        }

        var residual = Ref(ResidualInput(add, p.Node));
        var y = Produce(add.Output);
        return residual.Type == DataType.F32 && residual.IsDense && y.Type == DataType.F32 && y.IsDense && residual.Shape[^1] == p.N && y.Shape[^1] == p.N;
    }

    /// <summary>
    /// True when matmul <paramref name="p"/> runs its prompt batches on the hand-written f16 GEMM (<see cref="UseLibraryGemm"/>) and that adds
    /// the residual Add <paramref name="epilogue"/> in its store (<c>H_RES</c>) from <see cref="LibraryGemmMinRows"/> rows.
    /// </summary>
    private bool UseResidualF16Gemm(MatMulPlan p, MatMulEpilogue epilogue)
        => NativeGemmF16 && UseLibraryGemm(p, epilogue: false) && ResidualRowsDense(p, epilogue);

    /// <summary>
    /// True when matmul <paramref name="p"/> (on the fp8 GEMM, <see cref="UseFp8Gemm"/>) runs on the hand-written FP8 GEMM, whose prompt forms
    /// add the residual Add <paramref name="epilogue"/> in their store (<c>F8N_RES</c>; the decode forms keep the norm's add). Batch-invariant
    /// serving keeps it (#1648, <see cref="BatchInvariantFp8"/>): the store's add is the norm's f32 add (one round-to-nearest add of the same
    /// product), and products with a fixed K split add the residual to their slices' total.
    /// </summary>
    private bool UseResidualFp8Gemm(MatMulPlan p, MatMulEpilogue epilogue)
        => UseNativeFp8Gemm(p.W.Type, p.N, p.K) && !_multiGemmOf.ContainsKey(p.Node) && ResidualRowsDense(p, epilogue);

    /// <summary>
    /// True when matmul <paramref name="p"/> (on the FP4 GEMM, <see cref="UseNativeFp4Gemm(MatMulPlan)"/>) adds the residual Add
    /// <paramref name="epilogue"/> in the store of its prompt tiles (<c>F4_RES</c>, #1554; <see cref="Fp4ResidualMinRows"/>).
    /// The FP4 GEMM computes every row alike at every row count and the add is the norm's f32 add, so batch-invariant serving keeps it.
    /// With the bf16 residual stream (#1483, #1944) it reads and stores bf16 planes (<c>RES16_IN</c> / <c>RES16_OUT</c>, <see cref="ResidualBf16MinRows"/>).
    /// </summary>
    private bool UseResidualFp4Gemm(MatMulPlan p, MatMulEpilogue epilogue)
        => !_multiGemmOf.ContainsKey(p.Node) && ResidualRowsDense(p, epilogue);

    /// <summary>
    /// Lowers a residual Add + row norm unit with its matmul (<see cref="FoldResidualMatMuls"/>): the matmul with the Add as its epilogue where
    /// a GEMM adds the residual in its store (<see cref="LowerMatMul"/>), then the norm group, whose launch reads the stored sum for those
    /// batches (<see cref="RowNormStoredForm"/>) and adds the product to the residual itself for the others.
    /// </summary>
    private void LowerResidualMatMul(LoweringUnit unit)
    {
        var matmul = unit.MatMulHead!;
        var add = unit.Fused![0];
        var unapplied = LowerMatMul(matmul, new MatMulEpilogue([add], add.Output), residualNorm: true);
        var outer = _launchCondition;
        Func<Bindings, bool>? stored = unapplied is null ? null : b => (outer?.Invoke(b) ?? true) && !unapplied(b);
        LowerElementwise(unit.Fused, unit.FusedOutputs!, unit.NormTail, storedBy: stored);
    }
}
