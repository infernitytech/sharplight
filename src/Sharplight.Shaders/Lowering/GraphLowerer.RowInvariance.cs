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
