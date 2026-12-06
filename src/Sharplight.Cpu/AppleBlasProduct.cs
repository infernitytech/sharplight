using System.Runtime.CompilerServices;

namespace Sharplight.Cpu;

/// <summary>
/// One f32 product on Apple's Accelerate (<see cref="AppleBlas"/>, #1796) split into at most <see cref="AppleBlas.Splits"/> concurrent
/// <c>cblas_sgemm</c> calls (by rows when the product has at least as many rows as columns, else by columns; parts are multiples of 16, and fewer of them when
/// a part would fall below <see cref="AppleBlas.InOrder"/>'s sizes),
/// optionally starting from a bias: each call first fills its block of c with the bias and then accumulates with beta = 1, so every output's
/// chain of fused multiply-adds starts at the bias as in the NEON tiles. An op owns one instance (no per-run allocations).
/// </summary>
internal sealed unsafe class AppleBlasProduct
{
    private readonly Action<int> _body;
    private bool _transA;
    private bool _transB;
    private long _m;
    private long _n;
    private long _k;
    private float* _a;
    private long _lda;
    private float* _b;
    private long _ldb;
    private float* _c;
    private long _ldc;
    private float* _rowBias;
    private float* _columnBias;
    private int _parts;
    private bool _byRows;

    /// <summary>Creates the product state.</summary>
    public AppleBlasProduct()
    {
        _body = Part;
    }

    /// <summary>Tests / benchmarks: concurrent calls per product when positive, instead of <see cref="AppleBlas.Splits"/>.</summary>
    internal static int SplitsOverride;

    /// <summary>
    /// The block size that splits <paramref name="total"/> into the fewest blocks of at most <paramref name="maxBlock"/> (at least 1) whose
    /// sizes differ by at most one block's rounding, so no small remainder block falls below <see cref="AppleBlas.InOrder"/>'s sizes;
    /// <paramref name="smallest"/> is the size of the last, smallest block.
    /// </summary>
    public static long EvenBlock(long total, long maxBlock, out long smallest)
    {
        long blocks = (total + Math.Max(1, maxBlock) - 1) / Math.Max(1, maxBlock);
        long block = (total + blocks - 1) / blocks;
        smallest = total - (blocks - 1) * block;
        return block;
    }

    /// <summary>
    /// c [m, n] (row stride <paramref name="ldc"/>) = op(a) · op(b) (+ bias): a [m, k] (or [k, m] when <paramref name="transA"/>), b [k, n]
    /// (or [n, k] when <paramref name="transB"/>), all row-major. <paramref name="columnBias"/> [n] is added to every row,
    /// <paramref name="rowBias"/> [m] to every column (either or none).
    /// </summary>
    public void Run(bool transA, bool transB, long m, long n, long k, float* a, long lda, float* b, long ldb, float* c, long ldc,
        float* columnBias = null, float* rowBias = null)
    {
        if (Prepare(transA, transB, m, n, k, a, lda, b, ldb, c, ldc, columnBias, rowBias) == 1)
        {
            Part(0);
        }
        else
        {
            CpuParallel.For(_parts, _body);
        }
    }

    /// <summary>
    /// Sets up the product of <see cref="Run"/> without running it and returns its number of parts: the caller runs
    /// <see cref="Part"/>(0 .. parts - 1) itself, e.g. as the first items of a parallel loop whose other items do other work.
    /// </summary>
    public int Prepare(bool transA, bool transB, long m, long n, long k, float* a, long lda, float* b, long ldb, float* c, long ldc,
        float* columnBias = null, float* rowBias = null)
    {
        _transA = transA;
        _transB = transB;
        _m = m;
        _n = n;
        _k = k;
        _a = a;
        _lda = lda;
        _b = b;
        _ldb = ldb;
        _c = c;
        _ldc = ldc;
        _columnBias = columnBias;
        _rowBias = rowBias;
        _byRows = m >= n;
        int splits = SplitsOverride > 0 ? SplitsOverride : AppleBlas.Splits;
        _parts = (int)Math.Max(1, Math.Min(splits, ((_byRows ? m : n) + 63) / 64));
        while (_parts > 1 && !(_byRows ? AppleBlas.InOrder(m / _parts / 16 * 16, n, k) : AppleBlas.InOrder(m, n / _parts / 16 * 16, k)))
        {
            _parts--;
        }

        return _parts;
    }

    /// <summary>Runs part <paramref name="part"/> (one <c>cblas_sgemm</c> call on the calling thread) of the prepared product.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Part(int part)
    {
        long size = _byRows ? _m : _n;
        long s0 = size * part / _parts / 16 * 16;
        long s1 = part == _parts - 1 ? size : size * (part + 1) / _parts / 16 * 16;
        if (s1 <= s0)
        {
            return;
        }

        long r0 = _byRows ? s0 : 0;
        long rows = _byRows ? s1 - s0 : _m;
        long c0 = _byRows ? 0 : s0;
        long cols = _byRows ? _n : s1 - s0;
        float* a = _a + (_transA ? r0 : r0 * _lda);
        float* b = _b + (_transB ? c0 * _ldb : c0);
        float* c = _c + (r0 * _ldc) + c0;
        float beta = 0f;
        if (_columnBias != null || _rowBias != null)
        {
            beta = 1f;
            for (long r = 0; r < rows; r++)
            {
                var row = new Span<float>(c + (r * _ldc), (int)cols);
                if (_columnBias != null)
                {
                    new ReadOnlySpan<float>(_columnBias + c0, (int)cols).CopyTo(row);
                }
                else
                {
                    row.Fill(_rowBias[r0 + r]);
                }
            }
        }

        AppleBlas.Gemm(_transA, _transB, (int)rows, (int)cols, (int)_k, 1f, a, (int)_lda, b, (int)_ldb, beta, c, (int)_ldc);
    }
}
