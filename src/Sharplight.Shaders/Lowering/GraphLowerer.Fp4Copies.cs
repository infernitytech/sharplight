using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// FP4 activation rows (<see cref="ActivationCode.Fp4"/>) of root values written by the launch that produced them (a row norm, see
    /// <see cref="AddFp4CopyOutput"/>; the dual FP4 GEMM's store, see <see cref="EmitDualFp4Gemm"/>; the prompt attention, see
    /// <see cref="PlanAttentionFp4"/>) for steps of MinRows rows or more:
    /// the copy, the row length K and MinRows. Smaller steps quantize separately into the same rows (<see cref="QuantizedActivations"/>).
    /// </summary>
    private readonly Dictionary<Value, (TensorRef Copy, long K, long MinRows)> _fp4Copies = [];

    /// <summary>
    /// The values of <see cref="_fp4Copies"/> whose copy has a row per row of K values of the value and counts MinRows in those rows (the grouped
    /// dual FP4 GEMM's per-item rows, read by expert products whose x has several rows per token).
    /// </summary>
    private readonly HashSet<Value> _fp4ItemCopies = [];

    /// <summary>
    /// Root values whose FP4 activation rows are coded as the dual FP4 GEMM's row store codes them (<c>F4_QOUT</c>: each 16-value group against
    /// its exact scale, then <c>fp4_rescale</c>) at every step: the store's own steps and, through <c>quantize_fp4</c>'s <c>Q4N_EXACT</c> form,
    /// every other step and reader (#1476). So a row's codes, and every later value of the row, do not depend on the step's row count
    /// (#1110's batch invariance) while the store writes the rows of the larger steps. The prompt attention's FP4 output (<c>FN_F4OUT</c>,
    /// <see cref="PlanAttentionFp4"/>) codes in the same arithmetic and adds its output here too (#1900).
    /// </summary>
    private readonly HashSet<Value> _fp4ExactRoots = [];

    /// <summary>
    /// Adds an output of FP4 activation rows (the FP4 GEMM's x, see <see cref="RowNormKernelSource.Fp4Output"/>) for the first pass-2 value
    /// every reader of which is the FP4 GEMM (<see cref="PrefillCopyCode(Value, long)"/>), written for steps of <paramref name="minRows"/> rows
    /// or more (#1126: before, every such reader launched <c>quantize_fp4</c> on the norm's f32 rows; smaller steps still do, into the same
    /// rows). Returns the output's index, or null. <c>SHARPLIGHT_NORM_FP4_COPY=0</c> disables it.
    /// </summary>
    private int? AddFp4CopyOutput(IReadOnlyList<Value>? values, List<(TensorRef Ref, string Expr)> pass2Outputs, int count, List<Value> prefill, long minRows)
    {
        if (values is null || !DiagnosticSwitches.NormFp4Copy || !_compiler.CompilesCuda(_opt.Target) || !_opt.Has(DeviceFeatures.SubgroupOps)
            || _opt.SubgroupSize != 32)
        {
            return null;
        }

        for (int i = 0; i < count && i < values.Count; i++)
        {
            var value = values[i];
            var y = pass2Outputs[i].Ref;
            long k = y.Shape.Length == 0 ? 0 : y.Shape[^1];
            // The row passes through shared memory (4 bytes per value and a padding word per 32, next to the norm's own 1 KB).
            if (value.Type != DataType.F32 || y.Type != DataType.F32 || !y.IsDense || y.Buffer != _arena || k % 256 != 0 || k == 0
                || (k + k / 32) * 4 + 1024 > _opt.MaxSharedMemory || RootOf(value) != value || _fp4Copies.ContainsKey(value)
                || PrefillCopyCode(value, k)?.Code != ActivationCode.Fp4)
            {
                continue;
            }

            long rows = y.Shape.Aggregate(1L, (a, d) => a * d) / k;
            var copy = AllocateFp4Copy(value, rows, k, y.Symbol);
            _fp4Copies[value] = (copy, k, minRows);
            long[] words = [copy.Shape[0], copy.Shape[1] / 4];
            pass2Outputs.Add((new TensorRef(_arena, copy.ByteOffset, DataType.U32, words, TensorRef.DenseStrides(words), y.Symbol), pass2Outputs[i].Expr));
            prefill.Add(value);
            return pass2Outputs.Count - 1;
        }

        return null;
    }

    /// <summary>
    /// FP4 activation rows for <paramref name="rows"/> rows of <paramref name="k"/> values of <paramref name="value"/> in the arena (whole groups
    /// of <see cref="Fp4ActivationGroupRows"/> rows), live as long as the value.
    /// </summary>
    private TensorRef AllocateFp4Copy(Value value, long rows, long k, string? symbol)
    {
        long[] shape = [Fp4ActivationRows(rows), Fp4ActivationRowBytes(k)];
        var allocation = new object();
        long offset = _alloc.Allocate(allocation, shape[0] * shape[1]);
        if (!_rootScratch.TryGetValue(value, out var list))
        {
            _rootScratch[value] = list = [];
        }

        list.Add(allocation);
        return new TensorRef(_arena, offset, DataType.U8, shape, TensorRef.DenseStrides(shape), symbol);
    }

    /// <summary>
    /// The producer-written FP4 rows of <paramref name="root"/> and the smallest step they are written for, when they serve x (the root's own
    /// dense rows of <paramref name="k"/> values, one activation row per row of x); else null.
    /// </summary>
    private (TensorRef Copy, long MinRows)? ProducerFp4Copy(Value root, TensorRef x, long xStride, long k, long rowsPerLead)
        => _fp4Copies.TryGetValue(root, out var copy) && (rowsPerLead == 1 || _fp4ItemCopies.Contains(root)) && xStride == k && copy.K == k
           && x.ByteOffset == Ref(root).ByteOffset
            ? (copy.Copy, copy.MinRows) : null;

    /// <summary>Smallest step from which the dual FP4 GEMM can store FP4 rows (<see cref="Fp4StoreMinRows"/>): its 128-column tiles, above 64 rows.</summary>
    private const long Fp4StoreFirstRows = 65;

    /// <summary>
    /// The smallest step from which the dual FP4 GEMM of a gate / up pair writing <paramref name="output"/> (f32 rows <paramref name="y"/> of
    /// <paramref name="n"/> values) stores the FP4 activation rows of the FP4 GEMMs reading it (<c>F4_QOUT</c> of gemm_fp4_native.cu, then
    /// <c>fp4_rescale</c>) instead of f32 rows that <c>quantize_fp4</c> converts (#1126). long.MaxValue when that does not apply: a reader is
    /// not the FP4 GEMM, the value is a segment output, n is no multiple of 256, or the store is off. Only the 128-column tiles (above 64
    /// rows) store FP4 rows: there one warp holds a whole 16-value scale group of each of its rows.
    /// The store codes each group against its exact scale before the row's global scale is known, <c>quantize_fp4</c> against the rounded
    /// E4M3 scale: #1110 turned the store off, since the down projection's FP4 rows (and every later value of the row) differed between
    /// steps above and below 65 rows. Since #1476 every other step codes such a value's rows as the store does (<see cref="_fp4ExactRoots"/>,
    /// <c>Q4N_EXACT</c>), so the store is on again from 65 rows (<c>SHARPLIGHT_FP4_QSTORE_MIN_ROWS=n</c> moves the start, 0 turns it and the
    /// exact coding off): +1-3 % on Qwen3.8-27B-NVFP4 prompts (docs/benchmarks/1476.md).
    /// </summary>
    private long Fp4StoreMinRows(Value? output, TensorRef y, long n)
    {
        long min = DiagnosticSwitches.Fp4StoreMinRows ?? Fp4StoreFirstRows;
        if (min <= 0 || output is null || n % 256 != 0 || y.Type != DataType.F32 || !y.IsDense || y.Buffer != _arena || RootOf(output) != output
            || _fp4Copies.ContainsKey(output) || _seg.Outputs.Any(o => RootOf(o) == output) || PrefillCopyCode(output, n)?.Code != ActivationCode.Fp4)
        {
            return long.MaxValue;
        }

        return Math.Max(min, Fp4StoreFirstRows);
    }

    /// <summary>Rows per block of <c>fp4_rescale</c> (<see cref="Fp4RescaleKernel"/>).</summary>
    private const long Fp4RescaleRows = 4;

    /// <summary>
    /// The <c>fp4_rescale</c> kernel (<c>fp4_rescale.cu</c>) completing the FP4 rows of <paramref name="k"/> values that the dual FP4 GEMM
    /// stored with <c>F4_QOUT</c>: from the groups' exact scales it sets the row's global scale (the largest / 448) and writes the E4M3 scale plane.
    /// </summary>
    /// <remarks>One warp per row: a block of 128 threads covers <see cref="Fp4RescaleRows"/> rows.</remarks>
    private CompiledKernel Fp4RescaleKernel(long k)
        => _compiler.CompileCuda("fp4_rescale.cu", "", "fp4_rescale", 128, 0, _opt.Target, Macros(("K", k)), _opt.Cache, null, _opt.Compile.CancellationToken);
}
