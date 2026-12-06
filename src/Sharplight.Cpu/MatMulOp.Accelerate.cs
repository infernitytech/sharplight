using System.Runtime.CompilerServices;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>The GEMM path on Apple's Accelerate (<see cref="AppleBlas"/>, #1764).</summary>
internal sealed unsafe partial class MatMulOp
{
    /// <summary>
    /// Bytes of f32 weight rows decoded per <c>cblas_sgemm</c> call when a non-f32 weight is not kept as an f32 copy: the decoded
    /// chunk stays in the last-level cache (and the scratch small) whatever the weight's size.
    /// </summary>
    private const long AccelerateChunkBytes = 8L << 20;

    /// <summary>Tests: decoded rows per chunk instead of <see cref="AccelerateChunkBytes"/> when positive, and no f32 weight copy at all.</summary>
    internal static long AccelerateChunkRowsOverride;

    /// <summary>Tests: false builds new MatMul ops without the Accelerate path even where <see cref="AppleBlas.Enabled"/>.</summary>
    internal static bool AccelerateAllowed = true;

    /// <summary>
    /// Rows from which f32 weights take the Accelerate path instead of the NEON GEMM on their prepacked copy
    /// (<c>SHARPLIGHT_CPU_ACCELERATE_MIN_ROWS</c> overrides). Below it the product is bound by streaming the weight, which the NEON GEMM
    /// does on all cores and Accelerate on two (benchmarks/1764.md §1764.4, M6: 768x3072 at 8 rows NEON 0.085 ms vs 0.132, at 24 rows
    /// 0.143 vs 0.165, at 32 rows 0.250 vs 0.168; 4096x4096 at 16 rows 0.96 vs 1.08 ms, at 32 rows 1.54 vs 1.14). Other formats take
    /// Accelerate from <see cref="GemmMinRows"/>: the NEON GEMM decodes them per run, Accelerate reads their f32 copy (f16 / bf16
    /// 4096x4096 at 8 rows 2.1 / 1.9 ms vs 1.2 / 1.3).
    /// </summary>
    public static readonly int AccelerateF32MinRows = FeatureToggles.ReadInt("SHARPLIGHT_CPU_ACCELERATE_MIN_ROWS") is { } a && a > 0 ? a : 32;

    /// <summary>
    /// Whether products with integer-GEMM formats (Q8_0, ...) take the Accelerate path instead of the integer GEMM
    /// (<c>SHARPLIGHT_CPU_ACCELERATE_INT=1</c>; #1795 measurement, off by default).
    /// </summary>
    internal static bool AccelerateIntGemm = FeatureToggles.ReadBool("SHARPLIGHT_CPU_ACCELERATE_INT") is true;

    /// <summary>Tests / benchmarks: the minimum row count of the Accelerate path for every format when positive.</summary>
    internal static int AccelerateMinRowsOverride;

    /// <summary>Tests / benchmarks: concurrent calls per product when positive, instead of <see cref="AppleBlas.Splits"/>.</summary>
    internal static int AccelerateSplitsOverride;

    private static int AccelerateMinRowsFor(WeightFormat fmt)
    {
        return AccelerateMinRowsOverride > 0 ? AccelerateMinRowsOverride : fmt == WeightFormat.F32 ? AccelerateF32MinRows : 0;
    }

    private static int AccelerateSplits => AccelerateSplitsOverride > 0 ? AccelerateSplitsOverride : AppleBlas.Splits;

    /// <summary>Whether this product's GEMM path runs on Accelerate (<see cref="AppleBlas.Enabled"/>, no row decoder, int-sized dims).</summary>
    private readonly bool _accelerate;
    private readonly bool _staticWeight;
    private readonly Action<int> _decodeRowsBody;
    private readonly Action<int> _splitBody;

    /// <summary>
    /// A static non-f32 weight decoded to f32 rows [N, K] once (up to <see cref="PrepackMaxBytes"/>, like the NEON GEMM's packed copy of
    /// f32 weights; it stays allocated, so such a weight then takes its own size in f32 on top: 3x for f16 / bf16), or null.
    /// </summary>
    private float* _wf32;

    // Operands of the current Accelerate call (fields, so the parallel bodies need no closures).
    private float* _accA;
    private long _accLda;
    private float* _accB;
    private float* _accC;
    private long _accN0;
    private long _accCols;
    private int _decodeChunks;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RunAccelerate()
    {
        // Activation rows: in place when they are evenly spaced (dense or with a row stride), else gathered once.
        float* x0 = _xrows[0];
        long lda = _m > 1 ? _xrows[1] - x0 : _k;
        bool even = lda >= _k && lda <= int.MaxValue;
        for (long r = 2; even && r < _m; r++)
        {
            even = _xrows[r] == x0 + r * lda;
        }

        long gatherFloats = even ? 0 : _m * _k;
        bool chunked = _fmt != WeightFormat.F32 && _wf32 == null
            && (AccelerateChunkRowsOverride > 0 || !(_staticWeight && _n * _k * sizeof(float) <= PrepackMaxBytes));
        long chunkRows = !chunked ? 0
            : AccelerateChunkRowsOverride > 0 ? Math.Min(AccelerateChunkRowsOverride, _n)
            : Math.Clamp(AccelerateChunkBytes / (_k * sizeof(float)) / 16 * 16, 16, _n);
        float* scratch = gatherFloats + chunkRows * _k > 0
            ? (float*)ThreadScratch.Get(ThreadScratch.Caller, (gatherFloats + chunkRows * _k) * sizeof(float))
            : null;
        if (!even)
        {
            for (long r = 0; r < _m; r++)
            {
                Buffer.MemoryCopy(_xrows[r], scratch + r * _k, _k * sizeof(float), _k * sizeof(float));
            }

            x0 = scratch;
            lda = _k;
        }

        _accA = x0;
        _accLda = lda;
        _accC = (float*)_y.P;
        if (_fmt == WeightFormat.F32)
        {
            Multiply((float*)_w.P, 0, _n);
        }
        else if (!chunked)
        {
            if (_wf32 == null)
            {
                _wf32 = (float*)Mem.Alloc(_n * _k * sizeof(float), false);
                DecodeRows(_wf32, 0, _n);
            }

            Multiply(_wf32, 0, _n);
        }
        else
        {
            float* rows = scratch + gatherFloats;
            for (long n0 = 0; n0 < _n; n0 += chunkRows)
            {
                long cols = Math.Min(chunkRows, _n - n0);
                DecodeRows(rows, n0, cols);
                Multiply(rows, n0, cols);
            }
        }

        if (_epilogue is not null)
        {
            CpuParallel.For((int)Math.Min(_m, CpuParallel.Threads), _epilogueBody);
        }
    }

    /// <summary>Output columns [<paramref name="n0"/>, + <paramref name="cols"/>) from the f32 weight rows at <paramref name="b"/> (row stride K).</summary>
    private void Multiply(float* b, long n0, long cols)
    {
        _accB = b;
        _accN0 = n0;
        _accCols = cols;
        int splits = (int)Math.Min(AccelerateSplits, (cols + 63) / 64);
        if (splits <= 1)
        {
            AppleBlas.GemmTransB((int)_m, (int)cols, (int)_k, _accA, (int)_accLda, b, (int)_k, _accC + n0, (int)_n);
            return;
        }

        CpuParallel.For(splits, _splitBody);
    }

    /// <summary>One of <see cref="AppleBlas.Splits"/> column ranges (multiples of 16) of the current call.</summary>
    private void SplitBody(int part)
    {
        int splits = (int)Math.Min(AccelerateSplits, (_accCols + 63) / 64);
        long c0 = _accCols * part / splits / 16 * 16;
        long c1 = part == splits - 1 ? _accCols : _accCols * (part + 1) / splits / 16 * 16;
        if (c1 > c0)
        {
            AppleBlas.GemmTransB((int)_m, (int)(c1 - c0), (int)_k, _accA, (int)_accLda, _accB + c0 * _k, (int)_k, _accC + _accN0 + c0, (int)_n);
        }
    }

    /// <summary>Decodes weight rows [<paramref name="n0"/>, + <paramref name="count"/>) to f32 at <paramref name="dst"/> (row stride K), in parallel.</summary>
    private void DecodeRows(float* dst, long n0, long count)
    {
        _accB = dst;
        _accN0 = n0;
        _accCols = count;
        _decodeChunks = (int)Math.Min(count, CpuParallel.Threads * 4L);
        CpuParallel.For(_decodeChunks, _decodeRowsBody);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void DecodeRowsBody(int chunk)
    {
        long r0 = _accCols * chunk / _decodeChunks;
        long r1 = _accCols * (chunk + 1) / _decodeChunks;
        for (long r = r0; r < r1; r++)
        {
            Quant.Dequantize(_fmt, _w.P + (_accN0 + r) * _rowBytes, _k, _accB + r * _k);
        }
    }
}
