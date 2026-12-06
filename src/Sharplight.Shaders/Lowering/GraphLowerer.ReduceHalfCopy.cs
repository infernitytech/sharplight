using System.Globalization;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// The f16 copy of a matmul group's output (<see cref="EpilogueHalfCopy"/>, #1708) that <c>splitk_reduce</c> writes where it applies the
    /// group at the split row counts (#1748: an encoder's up projection with bias + GELU at batch 1, whose K splits): the copy, the range
    /// flags of a row-ranged copy (then <c>f16_range_fixup</c> follows the reduction), the group's f32 output and the row count from which every
    /// reader takes the copy (known after lowering; <c>MM_EPI_F16</c> 2 from there).
    /// </summary>
    private sealed class ReduceHalfStore(TensorRef copy, TensorRef? flags, TensorRef output, Func<long> skipFrom)
    {
        /// <summary>The f16 copy (dense rows of N halves; row-ranged when <see cref="Flags"/> is set).</summary>
        public TensorRef Copy { get; } = copy;

        /// <summary>The per-row flags of a row-ranged copy, or null for a plain one.</summary>
        public TensorRef? Flags { get; } = flags;

        /// <summary>The group's f32 output rows.</summary>
        public TensorRef Output { get; } = output;

        /// <summary>The row count from which every reader takes the copy (<see cref="long.MaxValue"/> when none is known).</summary>
        public Func<long> SkipFrom { get; } = skipFrom;

        /// <summary>What the reduction writes besides the output: the copy and the flags (its extra pointer arguments, in this order).</summary>
        public TensorRef[] Writes => Flags is null ? [Copy] : [Copy, Flags];

        /// <summary><paramref name="macros"/> with <c>MM_EPI_F16</c> = <paramref name="mode"/> (2: no f32 values below 2^15) and the range flags.</summary>
        public Dictionary<string, string> With(Dictionary<string, string> macros, int mode)
        {
            var m = new Dictionary<string, string>(macros) { ["MM_EPI_F16"] = mode.ToString(CultureInfo.InvariantCulture) };
            if (Flags is not null)
            {
                m["MM_EPI_F16_RANGE"] = "1";
            }

            return m;
        }
    }

    /// <summary>
    /// Whether the split-K reduction of <paramref name="p"/> (gemm_cm2's partials, then <c>splitk_reduce</c> applying
    /// <paramref name="epilogue"/>) writes the f16 copy of the group's output at its split row counts (#1748): the plain reduction serves
    /// every split row count there (not the fused split-K, the batch-invariant slice sums, the tensor-operation or workgroup-matrix forms,
    /// nor the hand-written decode GEMMs, which take only a lone bias row). <c>SHARPLIGHT_SPLIT_REDUCE_HALF_COPY=0</c> disables it.
    /// </summary>
    private bool SplitReduceWritesHalfCopy(MatMulPlan p, MatMulEpilogueCode epilogue)
        => DiagnosticSwitches.SplitReduceHalfCopy && !p.BatchInvariant && p.SliceMinRows == 0 && !p.WorkgroupMatrix && !p.TensorOpsSplit
           && !FusedSplitKUsable(p) && EpilogueBias(epilogue) is null;
}
