using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Row counts up to which every row of a step must come out bit-identical to a step of that row alone
    /// (<see cref="Runtime.CompileOptions.RowInvariantRows"/>, <c>SHARPLIGHT_ROW_INVARIANT</c>), capped at the matvec range.
    /// Such steps keep the single-row arithmetic: the f32 matvec (or, for formats whose single rows take the integer-dot matvec,
    /// its single-row layout) with the same K split per row, and decode attention with the single-row key split. The batched
    /// kernels they replace (integer-dot matvec on q8 activations, skinny tensor-core GEMM on f16 activations, fewer key
    /// splits) round differently, so speculative verification rows would not reproduce the tokens of plain decoding.
    /// </summary>
    private long InvariantRows => _plainRows ? 0 : Math.Clamp(DiagnosticSwitches.RowInvariantRows ?? _opt.Compile.RowInvariantRows, 0, MatvecMaxRows);

    /// <summary>
    /// True when <paramref name="plan"/>'s causal multi-sequence attention takes its form per run (batch-invariant serving,
    /// <see cref="Runtime.CompileOptions.BatchInvariant"/>, #1453): split-K decoding for runs shorter than <see cref="MixedFlashMinRunRows"/>
    /// rows with key ranges that follow each row's keys alone, flash attention for the longer runs, at every step (see
    /// <see cref="DecodeAttentionPlan.PerRun"/>). Without it a step's form follows its rows and runs (<see cref="FlashWhen"/>,
    /// <see cref="MixedAttention"/>) and the decode splits follow its rows, so a sequence's logits change with what else the step holds.
    /// Only where the hand-written flash kernel serves the long runs (<see cref="NativeFlashAttention"/>, CUDA) without causal key ranges:
    /// the decode rows' split partials then have the attention scratch to themselves (the generated flash kernels' key ranges would share it).
    /// </summary>
    private bool PerRunAttention(AttentionPlan plan)
        => _opt.Compile.BatchInvariant && plan.Runs is not null && !plan.Full && !plan.Cross && DiagnosticSwitches.AttentionMixed
           && NativeFlashAttention(plan) && CausalKeyRanges(plan) <= 1;

    /// <summary>
    /// Scratch the split partials of batch-invariant decode attention may take (<see cref="PerRunAttention"/>): every row of a step may split
    /// as a single row does, so the split count (the same for every step, as the split rule must be) is capped where the partials of all rows
    /// would need more. The decoder's memory fit does not count this scratch; it comes out of the device reserve (1 GiB by default, of which
    /// unplanned allocations take 60-570 MiB): 256 MiB ran a 64-slot, 4,096-token BatchBench decoder out of memory on the RTX 5090. Qwen3-8B at
    /// 2,048 rows per step: 3 key ranges per row at most, at 512 rows 15.
    /// </summary>
    private const long PerRunDecodeScratchBytes = 128L << 20;

    /// <summary>While set, <see cref="InvariantRows"/> is 0: rules evaluated as a compile without row-invariant rows makes them (<see cref="Plain{T}"/>).</summary>
    private bool _plainRows;

    /// <summary><paramref name="rule"/> as a compile without row-invariant rows evaluates it.</summary>
    private T Plain<T>(Func<T> rule)
    {
        bool saved = _plainRows;
        _plainRows = true;
        try
        {
            return rule();
        }
        finally
        {
            _plainRows = saved;
        }
    }

    /// <summary>
    /// First row count the integer-dot matvec serves for weights of <paramref name="type"/>: 1 where single rows use it too,
    /// else above both the f32 single-row matvec and the row-invariant range.
    /// </summary>
    private long IntDotFirstRow(DataType type)
    {
        long min = IntDotMinRows(type);
        return min > 1 ? Math.Max(min, InvariantRows + 1) : min;
    }

    /// <summary>True when a matvec bucket serving up to <paramref name="columns"/> rows (above half of it) holds row-invariant rows.</summary>
    private bool InvariantBucket(long columns) => columns > 1 && columns / 2 < InvariantRows;

    /// <summary>
    /// Whether the f32 matvec of [.., <paramref name="k"/>] weights of <paramref name="type"/> has a bucket of its own for up to
    /// <paramref name="columns"/> rows (the single-row kernel with more columns): row-invariant rows, or plain rows the skinny GEMM
    /// leaves to the matvec (<see cref="PlainMatvecRows"/>), or plain rows Metal serves in the single-row layout (<see cref="MetalPlainMatvecRows"/>).
    /// Returns the most rows that bucket serves, 0 without one: <paramref name="columns"/>, except for a bucket that only Metal's single-row layout asks for, which stops at
    /// <see cref="MetalPlainMatvecRows"/> (#949: Q4_0's 4-column bucket takes 3-row steps, 4-row steps go to the few-row MMA kernel).
    /// </summary>
    private long MatvecBucketRows(long columns, DataType type, long k, bool dual)
    {
        if (InvariantBucket(columns) || (columns > 1 && columns / 2 < PlainMatvecRows(type, k, dual)))
        {
            return columns;
        }

        long metal = MetalPlainMatvecRows(type, k);
        return columns > 2 && columns / 2 < metal ? Math.Min(columns, metal) : 0;
    }

    /// <summary>
    /// Rows up to which plain Metal steps of [.., <paramref name="k"/>] weights of <paramref name="type"/> run the f32 split-K single-row
    /// kernel with more columns (<see cref="MatvecBucketRows"/>, the row-invariant buckets' kernel, #904) ahead of the multi-column f32 matvec
    /// and the few-row MMA kernel (<see cref="FewRowMma"/>); 0 for none. Q4_0 up to 3 rows (2-row steps stay on the int-dot matvec,
    /// <see cref="MetalIntDotMaxRows"/>, so there is no 2-column bucket): Gemma 4 12B QAT 3-row steps 59.7 → 54.7 ms on the M6 (benchmarks §319).
    /// 4-row steps took this layout too until the per-block MMA form (#949, §357): there 67.8 → 58.8 ms, at 3 rows 54.9 → 57.7 ms, so
    /// the 4-column bucket stops at 3 rows (<see cref="MatvecBucketRows"/>).
    /// The K-quants keep the MMA kernel (Llama-3.1-8B Q4_K_M 4 rows 40.7 there, 44.1 in this layout; Qwen3-0.6B 5.03 against 6.12 ms).
    /// <c>SHARPLIGHT_METAL_MATVEC_ROWS=n</c> forces n for every format (0: none).
    /// </summary>
    private long MetalPlainMatvecRows(DataType type, long k)
    {
        if (_opt.Target != ShaderTarget.Metal || k < 1024 || k % 8 != 0)
        {
            return 0;
        }

        return Math.Clamp(DiagnosticSwitches.MetalPlainMatvecRows ?? (type == DataType.Q4_0 ? 3 : 0), 0L, MatvecMaxRows);
    }
}
