using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Split-f16 activation rows of root values written by the LayerNorm that produced them (#69): the rows in <c>split_rows</c>'
    /// layout (<see cref="ActivationCode.SplitF16"/>, or <see cref="ActivationCode.ScaledF16"/> under fast matrix precision) and the
    /// step row counts the norm writes them for. <see cref="QuantizedActivations"/> hands them to the split-f16 GEMMs instead of
    /// launching a split pass, and splits into the same rows for the other steps.
    /// </summary>
    private readonly Dictionary<Value, (TensorRef Copy, ActivationCode Code, Func<long, bool> Written)> _splitCopies = [];

    /// <summary>
    /// The split activation form (<see cref="ActivationCode.SplitF16"/> or <see cref="ActivationCode.ScaledF16"/>) when some MatMul
    /// of the segment reads <paramref name="value"/> (rows of <paramref name="k"/> values, at most <paramref name="rowsBound"/> of
    /// them) as x on the split-f16 GEMM, as <see cref="PlanMatMul"/> decides it; else null. A prediction: whether a reader takes the
    /// rows is checked after lowering (<see cref="ReadersUseCopy"/>) before the norm skips its f32 rows.
    /// </summary>
    private ActivationCode? SplitReaderCode(Value value, long k, long rowsBound)
    {
        bool any = false;
        foreach (var (node, input, _) in ReadersOfRoot(value))
        {
            if (input != 0 || node.Op.Name != "MatMul" || node.Inputs.Length < 2 || RootOf(node.Inputs[1]) == value)
            {
                continue;
            }

            var weight = node.Inputs[1];
            var w = _refs.TryGetValue(weight, out var stored) ? stored : null;
            var type = w?.Type ?? weight.Type;
            if (type != DataType.F32 || weight.Kind is not (ValueKind.Weight or ValueKind.Constant) || weight.Shape.Rank != 2
                || weight.Shape.Dims[0].IsSymbolic || weight.Shape.Dims[1].IsSymbolic || weight.Shape.Dims[1].Fixed != k)
            {
                continue;
            }

            long n = weight.Shape.Dims[0].Fixed;
            // Mirrors PlanMatMul: reduced precision's f32 matmuls take the split form though CoopUsable holds (ReducedScaledProducts).
            if ((!CoopUsable(node, type, k) || ReducedScaledProducts) && SplitHalfGemmUsable(node, type, k)
                && ((SplitHalfTensorOps && rowsBound > MatvecMaxRows) || ScaledMatrixProducts || !SmallCoopGrid(n, k, rowsBound, splitHalf: true, SplitHalfFrag8)))
            {
                any = true;
            }
        }

        return any ? ScaledMatrixProducts ? ActivationCode.ScaledF16 : ActivationCode.SplitF16 : null;
    }

    /// <summary>
    /// Split activation rows of <paramref name="value"/> (the dense f32 output <paramref name="y"/> of a LayerNorm about to be
    /// emitted) for the norm to write for the step row counts where <paramref name="written"/> holds; null unless a split-f16 GEMM
    /// reads the value as x (see <see cref="SplitReaderCode"/>). Returns the rows and their code.
    /// </summary>
    private (TensorRef Copy, ActivationCode Code)? ProducerSplitCopy(Value value, TensorRef y, Func<long, bool> written)
    {
        if (!DiagnosticSwitches.NormSplitCopy || ProducerSplitCode(value, y) is not { } code)
        {
            return null;
        }

        return (AddSplitCopy(value, y, code, written), code);
    }

    /// <summary>
    /// The split activation form a producer of <paramref name="value"/> (dense f32 rows <paramref name="y"/> in the arena, rows of a multiple
    /// of 32 values) would write for the split-f16 GEMMs reading it as x (<see cref="SplitReaderCode"/>); null when none does or the value
    /// already has split rows.
    /// </summary>
    private ActivationCode? ProducerSplitCode(Value value, TensorRef y)
    {
        long k = y.Shape.Length == 0 ? 0 : y.Shape[^1];
        if (value.Type != DataType.F32 || y.Type != DataType.F32 || !y.IsDense || y.Buffer != _arena
            || k % 32 != 0 || k == 0 || RootOf(value) != value || _splitCopies.ContainsKey(value) || _opt.SubgroupSize != 32)
        {
            return null;
        }

        long rows = y.Shape.Aggregate(1L, (a, d) => a * d) / k;
        long rowsBound = y.Symbol is null ? rows : _opt.Compile.Bound(y.Symbol) * (rows / y.Shape[0]);
        return SplitReaderCode(value, k, rowsBound);
    }

    /// <summary>Smallest step for which a fused row norm writes the split rows of <see cref="AddRowNormSplitOutput"/>: the steps the split-f16 GEMM runs.</summary>
    private long RowNormSplitMinRows => MatvecMaxRows + 1;

    /// <summary>
    /// Adds an output of split activation rows (<see cref="RowNormKernelSource.SplitOutput"/>, <c>split_rows</c>' layout) for the first of the
    /// <paramref name="count"/> pass-2 values of a fused row norm that a split-f16 GEMM reads as x (<see cref="SplitReaderCode"/>), written
    /// next to its f32 rows for steps of <see cref="RowNormSplitMinRows"/> rows or more (#1352: before, each such reader launched
    /// <c>split_rows</c> over the norm's f32 rows; smaller steps still split into the same rows). <paramref name="prefill"/> gets the value, so
    /// the norm skips its f32 rows where every reader takes the split rows. Returns the output's index, the halves per value (2, or 1 for
    /// <see cref="ActivationCode.ScaledF16"/>), the value and whether it was in <paramref name="prefill"/> already (another copy of it), or null. <c>SHARPLIGHT_ROW_NORM_SPLIT_COPY=0</c> disables it.
    /// </summary>
    private (int Index, int Halves, Value Value, bool OtherCopy)? AddRowNormSplitOutput(IReadOnlyList<Value>? values, List<(TensorRef Ref, string Expr)> pass2Outputs, int count, List<Value> prefill)
    {
        if (values is null || !DiagnosticSwitches.NormSplitCopy || !DiagnosticSwitches.RowNormSplitCopy || !_opt.Has(DeviceFeatures.SubgroupOps))
        {
            return null;
        }

        for (int i = 0; i < count && i < values.Count; i++)
        {
            var value = values[i];
            var y = pass2Outputs[i].Ref;
            long k = y.Shape.Length == 0 ? 0 : y.Shape[^1];
            // The row passes through shared memory (4 bytes per value and a padding word per 32, next to the norm's own 1 KB).
            if ((k + k / 32) * 4 + 1024 > _opt.MaxSharedMemory || ProducerSplitCode(value, y) is not { } code)
            {
                continue;
            }

            long minRows = RowNormSplitMinRows;
            var copy = AddSplitCopy(value, y, code, rows => rows >= minRows);
            long[] words = [copy.Shape[0], copy.Shape[1] / 4];
            pass2Outputs.Add((new TensorRef(_arena, copy.ByteOffset, DataType.U32, words, TensorRef.DenseStrides(words), y.Symbol), pass2Outputs[i].Expr));
            bool otherCopy = prefill.Contains(value);
            if (!otherCopy)
            {
                prefill.Add(value);
            }

            return (pass2Outputs.Count - 1, code == ActivationCode.ScaledF16 ? 1 : 2, value, otherCopy);
        }

        return null;
    }

    /// <summary>Bytes per row of the split activation form <paramref name="code"/> for rows of <paramref name="k"/> values.</summary>
    private static long SplitRowBytes(ActivationCode code, long k) => code switch
    {
        ActivationCode.ScaledF16 => 2 * k + 16,
        ActivationCode.SplitF16Blocks => 4 * k + (k / 8 + 15) / 16 * 16,
        ActivationCode.ScaledF16Blocks => 2 * k + (k / 8 + 15) / 16 * 16,
        _ => 4 * k + 16,
    };

    /// <summary>Allocates the split rows of <paramref name="value"/> (dense f32 <paramref name="y"/>) in form <paramref name="code"/> and notes them in <see cref="_splitCopies"/>.</summary>
    private TensorRef AddSplitCopy(Value value, TensorRef y, ActivationCode code, Func<long, bool> written)
    {
        long k = y.Shape[^1];
        long rows = y.Shape.Aggregate(1L, (a, d) => a * d) / k;
        long rowBytes = SplitRowBytes(code, k);
        var allocation = new object();
        long offset = _alloc.Allocate(allocation, rows * rowBytes);
        if (!_rootScratch.TryGetValue(value, out var list))
        {
            _rootScratch[value] = list = [];
        }

        list.Add(allocation);
        long[] shape = [rows, rowBytes];
        var copy = new TensorRef(_arena, offset, DataType.U8, shape, TensorRef.DenseStrides(shape), y.Symbol);
        _splitCopies[value] = (copy, code, written);
        return copy;
    }

    /// <summary>
    /// Block-split rows (<see cref="ActivationCode.SplitF16Blocks"/>, #429; under fast matrix precision the block-scaled hi parts,
    /// <see cref="ActivationCode.ScaledF16Blocks"/>, #835) of <paramref name="value"/>, the dense f32 output
    /// <paramref name="y"/> of split-f16 matmul <paramref name="p"/> (after its fused epilogue, if any), for its gemm_cm2 store or split-K
    /// reduction to write (<c>Y_SPLIT</c>) at every step its GEMM runs (more than <see cref="MatvecMaxRows"/> rows), when a split-f16 GEMM
    /// on f32 weights reads the value as x (<see cref="SplitReaderCode"/>). Such a reader then takes x with
    /// per-block scales (<c>X_BLOCKS</c>) instead of a <c>split_rows</c> pass over the f32 rows: no workgroup of the producing GEMM sees
    /// a whole row, but each subgroup sees whole 32-column blocks. Needs the mma accumulator layout (the store and the reader address
    /// accumulator elements by it): CUDA C++, or Vulkan on <see cref="DeviceFeatures.MatrixMmaLayout"/> devices (NVIDIA; #834).
    /// Null when not planned. <c>SplitOnly</c> becomes true once every reader is known to take the rows (<see cref="ReadersUseCopy"/>):
    /// the f32 rows are then not stored at those steps.
    /// </summary>
    private BlockSplitStore? ProducerBlockSplitCopy(MatMulPlan p, Value value, TensorRef y)
    {
        if (!DiagnosticSwitches.GemmSplitCopy || !(_compiler.CompilesCuda(_opt.Target) || _opt.Has(DeviceFeatures.MatrixMmaLayout))
            || p.WeightScales is null || _launchCondition is not null
            || (ScaledMatrixProducts && !DiagnosticSwitches.GemmScaledCopy)
            || value.Type != DataType.F32 || y.Type != DataType.F32 || !y.IsDense || y.Buffer != _arena || y.Shape.Length == 0 || y.Shape[^1] != p.N
            || p.N % 32 != 0 || RootOf(value) != value || _splitCopies.ContainsKey(value) || _opt.SubgroupSize != 32
            || p.Macros.GetValueOrDefault("Y_STRIDE") != p.N.ToString(System.Globalization.CultureInfo.InvariantCulture)
            || DiagnosticSwitches.GemmExtraMacros.Any())
        {
            return null;
        }

        long rows = y.Shape.Aggregate(1L, (a, d) => a * d) / p.N;
        long rowsBound = y.Symbol is null ? rows : _opt.Compile.Bound(y.Symbol) * (rows / y.Shape[0]);
        // The readers' form follows the precision: one for every split-f16 GEMM of the segment.
        bool fast = p.Macros.ContainsKey("SPLIT_PARTS");
        if (SplitReaderCode(value, p.N, rowsBound) != (fast ? ActivationCode.ScaledF16 : ActivationCode.SplitF16))
        {
            return null;
        }

        var code = BlockCodeOf(fast);
        var copy = AddSplitCopy(value, y, code, rows => rows > MatvecMaxRows);
        bool splitOnly = false;
        _deferredCopyChecks.Add(() => splitOnly = ReadersUseCopy(value, MatvecMaxRows + 1));
        return new BlockSplitStore(copy, code, () => splitOnly);
    }

    /// <summary>The per-block form of split activations: block-scaled hi parts for the single-product GEMM (<paramref name="fast"/>), else block-split.</summary>
    private static ActivationCode BlockCodeOf(bool fast) => fast ? ActivationCode.ScaledF16Blocks : ActivationCode.SplitF16Blocks;

    /// <summary>The block-split (or block-scaled, <paramref name="Code"/>) rows a split-f16 GEMM's store writes (<see cref="ProducerBlockSplitCopy"/>).</summary>
    private sealed record BlockSplitStore(TensorRef Copy, ActivationCode Code, Func<bool> SplitOnly)
    {
        /// <summary>
        /// Macros <paramref name="m"/> with <c>Y_SPLIT</c> <paramref name="mode"/> (1: also the f32 rows, 2: block-split rows only) and, for
        /// block-scaled rows, <c>Y_SPLIT_PARTS</c> 1.
        /// </summary>
        public Dictionary<string, string> With(Dictionary<string, string> m, int mode)
        {
            var result = new Dictionary<string, string>(m) { ["Y_SPLIT"] = mode.ToString(System.Globalization.CultureInfo.InvariantCulture) };
            if (Code == ActivationCode.ScaledF16Blocks)
            {
                result["Y_SPLIT_PARTS"] = "1";
            }

            return result;
        }
    }

    /// <summary>
    /// True when split-f16 matmul <paramref name="p"/> reads x as the block-split rows its producer writes (<see cref="ProducerBlockSplitCopy"/>):
    /// the GEMM then takes <c>X_BLOCKS</c> and <see cref="QuantizedActivations"/> the form <see cref="ActivationCode.SplitF16Blocks"/>
    /// (single product, <c>SPLIT_PARTS</c> 1: <see cref="ActivationCode.ScaledF16Blocks"/>).
    /// </summary>
    private bool ReadsBlockSplit(MatMulPlan p)
    {
        var root = RootOf(p.Node.Inputs[0]);
        var code = BlockCodeOf(p.Macros.ContainsKey("SPLIT_PARTS"));
        return p.WeightScales is not null && !p.Macros.ContainsKey("GEMM_FRAG8") && !p.Macros.ContainsKey("GEMM_TM") && _splitCopies.TryGetValue(root, out var copy)
               && copy.Code == code && NormSplitCopy(root, p.X, p.XStride, p.K, code) is not null;
    }

    /// <summary>
    /// The norm-written split rows of <paramref name="root"/> and the step row counts they are written for, when they serve x (the
    /// root's own dense rows of <paramref name="k"/> values) in the form <paramref name="code"/>; else null.
    /// </summary>
    private (TensorRef Copy, Func<long, bool> Written)? NormSplitCopy(Value root, TensorRef x, long xStride, long k, ActivationCode code)
        => _splitCopies.TryGetValue(root, out var copy) && copy.Code == code && xStride == k && x.ByteOffset == Ref(root).ByteOffset
           && copy.Copy.Shape[1] == SplitRowBytes(code, k)
            ? (copy.Copy, copy.Written) : null;

    /// <summary>
    /// The variants of a LayerNorm launch that may write split rows (<paramref name="split"/>, see <see cref="ProducerSplitCopy"/>):
    /// the kernel <paramref name="compile"/> builds from its macros, with LN_YS set (every variant takes the split rows' pointer) and,
    /// where <paramref name="writes"/> holds, LN_SPLIT 1 (f32 and split rows) or, at the steps (of <paramref name="rows"/> rows) from
    /// which every reader of the output is known to take the split rows (<see cref="ReadersUseCopyFrom"/>), 2 (split rows only).
    /// </summary>
    private List<KernelVariant> LayerNormSplitVariants(Value output, (TensorRef Copy, ActivationCode Code)? split, Dictionary<string, string> macros,
        Func<Dictionary<string, string>, CompiledKernel> compile, Func<Bindings, bool> when, Func<Bindings, Grid> grid, Func<Bindings, bool> writes,
        Func<Bindings, long> rows, long fromRows, long toRows)
    {
        if (split is not { } s)
        {
            return [new KernelVariant(when, compile(macros), grid)];
        }

        var copyMacros = new Dictionary<string, string>(macros);
        if (s.Code == ActivationCode.ScaledF16)
        {
            copyMacros["SPLIT_PARTS"] = "1";
        }

        return LayerNormCopyVariants(output, copyMacros, compile, when, grid, writes, rows, fromRows, toRows);
    }

    /// <summary>
    /// The variants of a LayerNorm launch that writes a copy of its output for its GEMM readers (split rows, or with LN_F16 in
    /// <paramref name="copyMacros"/> the f16 copy, #1708) through LN_YS: LN_SPLIT 0 where <paramref name="writes"/> does not hold, else 1 (f32
    /// rows and the copy) or, from the step at which every reader takes the copy (<see cref="ReadersUseCopyFrom"/>), 2 (the copy only).
    /// </summary>
    private List<KernelVariant> LayerNormCopyVariants(Value output, Dictionary<string, string> copyMacros,
        Func<Dictionary<string, string>, CompiledKernel> compile, Func<Bindings, bool> when, Func<Bindings, Grid> grid, Func<Bindings, bool> writes,
        Func<Bindings, long> rows, long fromRows, long toRows)
    {
        Dictionary<string, string> With(int mode)
        {
            var m = new Dictionary<string, string>(copyMacros) { ["LN_YS"] = "1" };
            if (mode > 0)
            {
                m["LN_SPLIT"] = mode.ToString(System.Globalization.CultureInfo.InvariantCulture);
            }

            return m;
        }

        long skipFrom = long.MaxValue;
        _deferredCopyChecks.Add(() => skipFrom = ReadersUseCopyFrom(output, fromRows, toRows));
        return
        [
            new KernelVariant(b => when(b) && !writes(b), compile(With(0)), grid),
            new KernelVariant(b => when(b) && writes(b) && rows(b) < skipFrom, compile(With(1)), grid),
            new KernelVariant(b => when(b) && writes(b) && rows(b) >= skipFrom, compile(With(2)), grid),
        ];
    }
}
