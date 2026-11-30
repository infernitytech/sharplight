using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

public sealed partial class GraphLowerer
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
        foreach (var node in _seg.Nodes)
        {
            if (node.Op.Name != "MatMul" || node.Inputs.Length < 2 || RootOf(node.Inputs[0]) != value || RootOf(node.Inputs[1]) == value)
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
            if (!CoopUsable(node, type, k) && SplitHalfGemmUsable(node, type, k)
                && (FastMatrixProducts || !SmallCoopGrid(n, k, rowsBound, splitHalf: true)))
            {
                any = true;
            }
        }

        return any ? FastMatrixProducts ? ActivationCode.ScaledF16 : ActivationCode.SplitF16 : null;
    }

    /// <summary>
    /// Split activation rows of <paramref name="value"/> (the dense f32 output <paramref name="y"/> of a LayerNorm about to be
    /// emitted) for the norm to write for the step row counts where <paramref name="written"/> holds; null unless a split-f16 GEMM
    /// reads the value as x (see <see cref="SplitReaderCode"/>). Returns the rows and their code.
    /// </summary>
    private (TensorRef Copy, ActivationCode Code)? ProducerSplitCopy(Value value, TensorRef y, Func<long, bool> written)
    {
        long k = y.Shape.Length == 0 ? 0 : y.Shape[^1];
        if (!DiagnosticSwitches.NormSplitCopy || value.Type != DataType.F32 || y.Type != DataType.F32 || !y.IsDense || y.Buffer != _arena
            || k % 32 != 0 || k == 0 || RootOf(value) != value || _splitCopies.ContainsKey(value) || _opt.SubgroupSize != 32)
        {
            return null;
        }

        long rows = y.Shape.Aggregate(1L, (a, d) => a * d) / k;
        long rowsBound = y.Symbol is null ? rows : _opt.Compile.Bound(y.Symbol) * (rows / y.Shape[0]);
        if (SplitReaderCode(value, k, rowsBound) is not { } code)
        {
            return null;
        }

        long rowBytes = (code == ActivationCode.ScaledF16 ? 2 : 4) * k + 16;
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
        return (copy, code);
    }

    /// <summary>
    /// The norm-written split rows of <paramref name="root"/> and the step row counts they are written for, when they serve x (the
    /// root's own dense rows of <paramref name="k"/> values) in the form <paramref name="code"/>; else null.
    /// </summary>
    private (TensorRef Copy, Func<long, bool> Written)? NormSplitCopy(Value root, TensorRef x, long xStride, long k, ActivationCode code)
        => _splitCopies.TryGetValue(root, out var copy) && copy.Code == code && xStride == k && x.ByteOffset == Ref(root).ByteOffset
           && copy.Copy.Shape[1] == (code == ActivationCode.ScaledF16 ? 2 : 4) * k + 16
            ? (copy.Copy, copy.Written) : null;

    /// <summary>
    /// The variants of a LayerNorm launch that may write split rows (<paramref name="split"/>, see <see cref="ProducerSplitCopy"/>):
    /// the kernel <paramref name="compile"/> builds from its macros, with LN_YS set (every variant takes the split rows' pointer) and,
    /// where <paramref name="writes"/> holds, LN_SPLIT 1 (f32 and split rows) or, once every reader of the output is known to take
    /// the split rows for those steps, 2 (split rows only).
    /// </summary>
    private List<KernelVariant> LayerNormSplitVariants(Value output, (TensorRef Copy, ActivationCode Code)? split, Dictionary<string, string> macros,
        Func<Dictionary<string, string>, CompiledKernel> compile, Func<Bindings, bool> when, Func<Bindings, Grid> grid, Func<Bindings, bool> writes,
        long fromRows, long toRows)
    {
        if (split is not { } s)
        {
            return [new KernelVariant(when, compile(macros), grid)];
        }

        Dictionary<string, string> With(int mode)
        {
            var m = new Dictionary<string, string>(macros) { ["LN_YS"] = "1" };
            if (mode > 0)
            {
                m["LN_SPLIT"] = mode.ToString(System.Globalization.CultureInfo.InvariantCulture);
            }

            if (s.Code == ActivationCode.ScaledF16)
            {
                m["SPLIT_PARTS"] = "1";
            }

            return m;
        }

        bool skip = false;
        _deferredCopyChecks.Add(() => skip = ReadersUseCopy(output, fromRows, toRows));
        return
        [
            new KernelVariant(b => when(b) && !writes(b), compile(With(0)), grid),
            new KernelVariant(b => when(b) && writes(b) && !skip, compile(With(1)), grid),
            new KernelVariant(b => when(b) && writes(b) && skip, compile(With(2)), grid),
        ];
    }
}
