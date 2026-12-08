using System.Runtime.CompilerServices;

namespace Sharplight.Cpu;

/// <summary>
/// Integer products beside Accelerate (#1812, the <see cref="DynamicInt8MatMulOp"/> form of #1795's <c>MatMulOp.Hybrid.cs</c>): on Macs with SME,
/// from <see cref="MatMulOp.IntGemmAccelerateMinRows"/> rows the first <see cref="MatMulOp.IntGemmAccelerateShare"/> percent of the columns
/// (<see cref="SmallRowsShare"/> below <see cref="SmallRowsBelow"/> rows)
/// are one <c>cblas_sgemm</c> call on the SME unit while the other cores run the <c>sdot</c> tiles on the rest. Its operands are the same
/// integers as the tiles': the activation codes the packing writes as floats too (<see cref="IntGemm.PackDynamic"/>), and a float copy of
/// the first weight rows' int8 codes (under the process-wide <see cref="MatMulOp.IntGemmAccelerateMemoryBytes"/>). Products of the codes are
/// exact in f32 and so are their sums below 2^24 (the tiles sum each <see cref="IntGemm.KC"/> chunk in int32, #1802, and add the chunks
/// in f32), so the share's columns are bit-equal to the integer tiles'. <see cref="Finish"/> and the epilogue then run over those columns.
/// </summary>
internal sealed unsafe partial class DynamicInt8MatMulOp
{
    private readonly bool _accelerate;
    private readonly Action<int> _shareBody;
    private readonly Action<int> _shareFinishBody;
    private readonly Action<int> _decodeShareBody;

    /// <summary>Columns [0, this) of the current run computed on Accelerate (a multiple of <see cref="IntGemm.NR"/>), or 0.</summary>
    private long _shareCols;

    /// <summary>First integer-GEMM panel of the current run (<see cref="_shareCols"/> / NR).</summary>
    private int _panel0;

    /// <summary>The weight codes of rows [0, <see cref="_wShareRows"/>) as floats [rows, K], or null.</summary>
    private float* _wShare;
    private long _wShareRows;

    /// <summary>The current run's activation codes as floats [M, K] (written by the packing).</summary>
    private float* _codesF32;
    private int _shareCalls;
    private int _shareTasks;
    private int _shareNext;
    private int _decodeChunks;

    /// <summary>Tests: the columns the last run computed on Accelerate or the native int8 kernel (0: integer tiles only).</summary>
    internal long ShareColumns => _shareCols;

    /// <summary>
    /// Rows below which the share is at most <see cref="SmallRowsShare"/> percent: with the whole-chunk integer tiles (#1802) a 30 % share
    /// beat 40 % from 128 to 788 rows and 40 % won from 1,576 (benchmarks/1812.md §1812.1). The smaller share uses a prefix of the same copy.
    /// </summary>
    internal static int SmallRowsBelow = 1024;

    /// <summary>The share's percent below <see cref="SmallRowsBelow"/> rows (tests / benchmarks: 100 = <see cref="MatMulOp.IntGemmAccelerateShare"/> everywhere).</summary>
    internal static int SmallRowsShare = 30;

    /// <summary>Percent of the columns on Accelerate for a run of <paramref name="m"/> rows (before the row minimum and the budget).</summary>
    internal static int ShareFor(long m) => m < SmallRowsBelow ? Math.Min(MatMulOp.IntGemmAccelerateShare, SmallRowsShare) : MatMulOp.IntGemmAccelerateShare;

    /// <summary>Picks <see cref="_shareCols"/> for this run and prepares the weight copy and the activation operand it needs.</summary>
    private void PlanShare()
    {
        _shareCols = 0;
        _panel0 = 0;
        if (PlanNativeShare())
        {
            return;
        }

        int share = MatMulOp.IntGemmAccelerateShare;
        long copyCols = _n * share / 100 / IntGemm.NR * IntGemm.NR;
        long cols = _n * ShareFor(_m) / 100 / IntGemm.NR * IntGemm.NR;
        if (share <= 0 || !_accelerate || _m < MatMulOp.IntGemmAccelerateMinRows || _m > int.MaxValue || cols <= 0)
        {
            return;
        }

        // The copy holds the full share's rows, so runs below and above SmallRowsBelow share it.
        if (_wShareRows != copyCols)
        {
            long bytes = copyCols * _k * sizeof(float);
            if (!MatMulOp.TryReserveHybridCopy(bytes))
            {
                return;
            }

            FreeShareCopy();
            _wShare = (float*)Mem.Alloc(bytes, false);
            _wShareRows = copyCols;
            _decodeChunks = (int)Math.Min(copyCols, CpuParallel.Threads * 4L);
            CpuParallel.For(_decodeChunks, _decodeShareBody);
        }

        _codesF32 = (float*)ThreadScratch.Get(ThreadScratch.CallerOperand, _m * _k * sizeof(float));
        _shareCols = cols;
        _panel0 = (int)(cols / IntGemm.NR);
        _shareCalls = (int)Math.Clamp(Math.Min(MatMulOp.IntGemmAccelerateCalls, CpuParallel.Threads - 1), 1, Math.Max(1, cols / 64));
    }

    private void FreeShareCopy()
    {
        if (_wShare != null)
        {
            Mem.Free((byte*)_wShare);
            MatMulOp.ReleaseHybridCopy(_wShareRows * _k * sizeof(float));
            _wShare = null;
            _wShareRows = 0;
        }
    }

    /// <summary>Weight rows of one chunk: the int8 codes of their Q8_0 blocks (scale 1) as floats.</summary>
    private void DecodeShareBody(int chunk)
    {
        long r0 = _wShareRows * chunk / _decodeChunks;
        long r1 = _wShareRows * (chunk + 1) / _decodeChunks;
        int blockSize = Quant.BlockSize(WeightFormat.Q8_0);
        int blockBytes = Quant.BlockBytes(WeightFormat.Q8_0);
        for (long r = r0; r < r1; r++)
        {
            float* dst = _wShare + r * _k;
            for (long b = 0; b < _k / blockSize; b++)
            {
                sbyte* q = (sbyte*)(_w + r * _rowBytes + b * blockBytes + 2);
                for (int i = 0; i < blockSize; i++)
                {
                    dst[b * blockSize + i] = q[i];
                }
            }
        }
    }

    /// <summary>
    /// Runs the integer tiles of columns [<see cref="_shareCols"/>, N) beside the Accelerate calls of [0, <see cref="_shareCols"/>), then
    /// <see cref="Finish"/> and the epilogue of the share's columns as a parallel pass (overlapping that pass with the integer tasks
    /// measured no faster, benchmarks/1812.md).
    /// </summary>
    private void RunShare(int intTasks)
    {
        _shareTasks = intTasks;
        _shareNext = 0;
        CpuParallel.For(CpuParallel.Threads, _shareBody);
        CpuParallel.For((int)Math.Min(_m, CpuParallel.Threads), _shareFinishBody);
    }

    /// <summary>One participant: items below the call count make one Accelerate or native-kernel call first; all then claim integer tasks.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ShareBody(int item)
    {
        if (item < _shareCalls && _nativeA != null)
        {
            NativeShareCall(item);
        }
        else if (item < _shareCalls)
        {
            long c0 = _shareCols * item / _shareCalls / 16 * 16;
            long c1 = item == _shareCalls - 1 ? _shareCols : _shareCols * (item + 1) / _shareCalls / 16 * 16;
            if (c1 > c0)
            {
                AppleBlas.GemmTransB((int)_m, (int)(c1 - c0), (int)_k, _codesF32, (int)_k, _wShare + c0 * _k, (int)_k, (float*)_y.P + c0, (int)_n);
            }
        }

        int task;
        while ((task = Interlocked.Increment(ref _shareNext) - 1) < _shareTasks)
        {
            GemmBody(task);
        }
    }

    /// <summary><see cref="Finish"/> and the epilogue over the share's columns, one block of rows per task.</summary>
    private void ShareFinishBody(int chunk)
    {
        int chunks = (int)Math.Min(_m, CpuParallel.Threads);
        long r0 = _m * chunk / chunks;
        long r1 = _m * (chunk + 1) / chunks;
        float* c = (float*)_y.P + r0 * _n;
        Finish(c, (int)(r1 - r0), 0, (int)_shareCols);
        _epilogue?.ApplyTile(c, _n, r0 * _n, (int)(r1 - r0), (int)_shareCols);
    }
}
