using System.Runtime.CompilerServices;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>The products on Apple's Accelerate (<see cref="AppleBlas"/>, #1796).</summary>
internal sealed unsafe partial class BatchMatMulOp
{
    /// <summary>Tests: false builds new ops without the Accelerate path even where <see cref="AppleBlas.Enabled"/>.</summary>
    internal static bool AccelerateAllowed = true;

    /// <summary>
    /// Rows (M) from which a product runs on Accelerate (<c>SHARPLIGHT_CPU_ACCELERATE_BMM_MIN_ROWS</c> overrides); fewer rows stay on the
    /// NEON tiles on all cores (benchmarks/1796.md).
    /// </summary>
    internal static int AccelerateMinRows = FeatureToggles.ReadInt("SHARPLIGHT_CPU_ACCELERATE_BMM_MIN_ROWS") is { } r && r > 0 ? r : 16;

    private readonly bool _accelerate;
    private readonly Action<int> _accelerateBody;

    // The current Accelerate run (fields, so the parallel body needs no closure).
    private bool _accTransA;
    private bool _accTransB;
    private int _accLda;
    private int _accLdb;
    private long _accParts;
    private long _accItems;
    private int _accWorkers;

    /// <summary>
    /// Runs the product on Accelerate when both operands have a unit stride along one of their matrix axes (cblas layouts), alpha is 1 or
    /// a power of two (the NEON path scales a before the products, Accelerate the sums: equal only then), all sizes fit an int, M is at
    /// least <see cref="AccelerateMinRows"/> and the calls are large enough to sum in order (<see cref="AppleBlas.InOrder"/>). One call per batch item (or per column part of a single item), at most
    /// <see cref="AppleBlas.Splits"/> calls at a time.
    /// </summary>
    private bool TryRunAccelerate()
    {
        if (_m < AccelerateMinRows || _m > int.MaxValue || _n > int.MaxValue || _k > int.MaxValue || !ExactScale(_alpha)
            || !Layout(_m, _k, _asm, _ask, out _accTransA, out _accLda) || !Layout(_k, _n, _bsk, _bsn, out _accTransB, out _accLdb))
        {
            return false;
        }

        if (!AppleBlas.InOrder(_m, _n, _k))
        {
            return false;
        }

        int splits = AppleBlas.Splits;
        _accParts = _batch >= splits ? 1 : Math.Max(1, Math.Min((splits + _batch - 1) / _batch, (_n + 63) / 64));
        while (_accParts > 1 && !AppleBlas.InOrder(_m, _n / _accParts / 16 * 16, _k))
        {
            _accParts--;
        }

        _accItems = _batch * _accParts;
        _accWorkers = (int)Math.Min(splits, _accItems);
        if (_accWorkers <= 1)
        {
            AccelerateBody(0);
        }
        else
        {
            CpuParallel.For(_accWorkers, _accelerateBody);
        }

        return true;
    }

    /// <summary>Whether multiplying by <paramref name="alpha"/> is exact (1 or a normal power of two).</summary>
    private static bool ExactScale(float alpha)
    {
        int bits = BitConverter.SingleToInt32Bits(alpha);
        int exponent = (bits >> 23) & 0xFF;
        return (bits & 0x7FFFFF) == 0 && exponent is > 0 and < 0xFF;
    }

    /// <summary>
    /// The cblas layout of a row-major-indexed matrix [<paramref name="rows"/>, <paramref name="cols"/>] with element strides
    /// <paramref name="sr"/> / <paramref name="sc"/>: plain (unit column stride, leading dimension <paramref name="sr"/>) or transposed (unit
    /// row stride, leading dimension <paramref name="sc"/>); false when neither stride fits.
    /// </summary>
    private static bool Layout(long rows, long cols, long sr, long sc, out bool trans, out int ld)
    {
        trans = false;
        ld = 0;
        if ((sc == 1 || cols == 1) && (rows == 1 || (sr >= cols && sr <= int.MaxValue)))
        {
            ld = rows == 1 ? (int)cols : (int)sr;
            return true;
        }

        if ((sr == 1 || rows == 1) && (cols == 1 || (sc >= rows && sc <= int.MaxValue)))
        {
            trans = true;
            ld = cols == 1 ? (int)rows : (int)sc;
            return true;
        }

        return false;
    }

    /// <summary>Worker <paramref name="worker"/>'s share of the (batch item, column part) calls, in order.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void AccelerateBody(int worker)
    {
        long first = _accItems * worker / _accWorkers;
        long last = _accItems * (worker + 1) / _accWorkers;
        for (long item = first; item < last; item++)
        {
            long bi = item / _accParts;
            long part = item % _accParts;
            long c0 = _n * part / _accParts / 16 * 16;
            long c1 = part == _accParts - 1 ? _n : _n * (part + 1) / _accParts / 16 * 16;
            if (c1 <= c0)
            {
                continue;
            }

            BatchOffsets(bi, out long ao, out long bo);
            float* a = (float*)_a.P + ao;
            float* b = (float*)_b.P + bo + (c0 * _bsn);
            float* c = (float*)_y.P + (bi * _m * _n) + c0;
            AppleBlas.Gemm(_accTransA, _accTransB, (int)_m, (int)(c1 - c0), (int)_k, _alpha, a, _accLda, b, _accLdb, 0f, c, (int)_n);
        }
    }
}
