using System.Runtime.CompilerServices;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// Integer GEMM beside Accelerate (#1795): on Apple silicon with SME, a fixed share of an integer-GEMM product's columns runs as
/// <c>cblas_sgemm</c> calls on the SME unit (from a decoded f32 copy of those weight rows) while the other cores run the <c>sdot</c>
/// tiles on the remaining columns; a thread whose Accelerate call is done joins the integer tiles.
/// </summary>
internal sealed unsafe partial class MatMulOp
{
    /// <summary>
    /// Percent of an integer-GEMM product's columns computed on Accelerate at the same time (<c>SHARPLIGHT_CPU_INT_GEMM_ACCELERATE_SHARE=n</c>,
    /// 0 = off). Fixed per weight shape (not balanced at run time), so which columns take the f32 path never depends on timing.
    /// </summary>
    internal static int IntGemmAccelerateShare = FeatureToggles.ReadInt("SHARPLIGHT_CPU_INT_GEMM_ACCELERATE_SHARE") is { } s && s is >= 0 and < 100 ? s : 40;

    /// <summary>Concurrent Accelerate calls of the share (<c>SHARPLIGHT_CPU_INT_GEMM_ACCELERATE_CALLS=n</c>).</summary>
    internal static int IntGemmAccelerateCalls = FeatureToggles.ReadInt("SHARPLIGHT_CPU_INT_GEMM_ACCELERATE_CALLS") is { } c && c > 0 ? c : 1;

    /// <summary>Rows from which an integer-GEMM product gives a share of its columns to Accelerate.</summary>
    internal static int IntGemmAccelerateMinRows = FeatureToggles.ReadInt("SHARPLIGHT_CPU_INT_GEMM_ACCELERATE_MIN_ROWS") is { } r && r > 0 ? r : 64;

    /// <summary>
    /// Bytes all MatMul ops of the process may hold as decoded f32 copies for the Accelerate share
    /// (<c>SHARPLIGHT_CPU_INT_GEMM_ACCELERATE_MEMORY_MB=n</c>); products whose copy no longer fits run on the integer tiles alone.
    /// </summary>
    internal static long IntGemmAccelerateMemoryBytes =
        (FeatureToggles.ReadLong("SHARPLIGHT_CPU_INT_GEMM_ACCELERATE_MEMORY_MB") is { } mb && mb >= 0 ? mb : 1024) << 20;

    private static long s_hybridCopyBytes;

    /// <summary>Takes <paramref name="bytes"/> of <see cref="IntGemmAccelerateMemoryBytes"/> for a decoded copy (all ops of the process), or false.</summary>
    internal static bool TryReserveHybridCopy(long bytes)
    {
        if (Interlocked.Add(ref s_hybridCopyBytes, bytes) > IntGemmAccelerateMemoryBytes)
        {
            Interlocked.Add(ref s_hybridCopyBytes, -bytes);
            return false;
        }

        return true;
    }

    /// <summary>Returns <paramref name="bytes"/> taken by <see cref="TryReserveHybridCopy"/>.</summary>
    internal static void ReleaseHybridCopy(long bytes)
    {
        Interlocked.Add(ref s_hybridCopyBytes, -bytes);
    }

    /// <summary>Columns [0, this) of the current integer-GEMM run computed on Accelerate (a multiple of <see cref="IntGemm.NR"/>), or 0.</summary>
    private long _hybridCols;

    /// <summary>First integer-GEMM panel of the current run (<see cref="_hybridCols"/> / NR).</summary>
    private int _panel0;

    /// <summary>The decoded f32 rows [<see cref="_whybRows"/>, K] of a static weight for the Accelerate share, or null.</summary>
    private float* _whyb;
    private long _whybRows;
    private float* _hybA;
    private long _hybLda;
    private int _hybCalls;
    private int _hybTasks;
    private int _hybNext;

    /// <summary>Picks <see cref="_hybridCols"/> for this run and prepares the f32 rows and activation operand it needs.</summary>
    private void PlanHybrid()
    {
        _hybridCols = 0;
        _panel0 = 0;
        int share = IntGemmAccelerateShare;
        if (share <= 0 || !_accelerate || !_staticWeight || _m < IntGemmAccelerateMinRows || _m > int.MaxValue)
        {
            return;
        }

        float* x0 = _xrows[0];
        long lda = _m > 1 ? _xrows[1] - x0 : _k;
        bool even = lda >= _k && lda <= int.MaxValue;
        for (long r = 2; even && r < _m; r++)
        {
            even = _xrows[r] == x0 + r * lda;
        }

        long cols = _n * share / 100 / IntGemm.NR * IntGemm.NR;
        if (!even || cols <= 0)
        {
            return;
        }

        if (_whybRows != cols)
        {
            long bytes = cols * _k * sizeof(float);
            if (!TryReserveHybridCopy(bytes))
            {
                return;
            }

            FreeHybridCopy();
            _whyb = (float*)Mem.Alloc(bytes, false);
            _whybRows = cols;
            _accB = _whyb;
            _accN0 = 0;
            _accCols = cols;
            _decodeChunks = (int)Math.Min(cols, CpuParallel.Threads * 4L);
            CpuParallel.For(_decodeChunks, _decodeRowsBody);
        }

        _hybA = x0;
        _hybLda = lda;
        _hybridCols = cols;
        _panel0 = (int)(cols / IntGemm.NR);
        _hybCalls = (int)Math.Clamp(Math.Min(IntGemmAccelerateCalls, CpuParallel.Threads - 1), 1, Math.Max(1, cols / 64));
    }

    private void FreeHybridCopy()
    {
        if (_whyb != null)
        {
            Mem.Free((byte*)_whyb);
            ReleaseHybridCopy(_whybRows * _k * sizeof(float));
            _whyb = null;
            _whybRows = 0;
        }
    }

    /// <summary>Runs the integer tiles of columns [<see cref="_hybridCols"/>, N) beside the Accelerate calls of [0, <see cref="_hybridCols"/>).</summary>
    private void RunHybrid(int intTasks)
    {
        _hybTasks = intTasks;
        _hybNext = 0;
        CpuParallel.For(CpuParallel.Threads, _hybridBody);
        if (_epilogue is not null)
        {
            CpuParallel.For((int)Math.Min(_m, CpuParallel.Threads), _hybridEpilogueBody);
        }
    }

    /// <summary>One participant of a hybrid run: items below the call count make one Accelerate call first; all then claim integer tasks.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void HybridBody(int item)
    {
        if (item < _hybCalls)
        {
            long c0 = _hybridCols * item / _hybCalls / 16 * 16;
            long c1 = item == _hybCalls - 1 ? _hybridCols : _hybridCols * (item + 1) / _hybCalls / 16 * 16;
            if (c1 > c0)
            {
                AppleBlas.GemmTransB((int)_m, (int)(c1 - c0), (int)_k, _hybA, (int)_hybLda, _whyb + c0 * _k, (int)_k, (float*)_y.P + c0, (int)_n);
            }
        }

        int task;
        while ((task = Interlocked.Increment(ref _hybNext) - 1) < _hybTasks)
        {
            IntGemmBody(task);
        }
    }

    /// <summary>Epilogue of the Accelerate share's columns, one block of rows per task.</summary>
    private void HybridEpilogueBody(int chunk)
    {
        int chunks = (int)Math.Min(_m, CpuParallel.Threads);
        long r0 = _m * chunk / chunks;
        long r1 = _m * (chunk + 1) / chunks;
        _epilogue!.ApplyTile((float*)_y.P + r0 * _n, _n, r0 * _n, (int)(r1 - r0), (int)_hybridCols);
    }
}
