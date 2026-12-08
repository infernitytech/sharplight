using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// The column share on a native int8 kernel (<see cref="NativeInt8"/>): the SME kernel of Apple M4+ (#1803, <see cref="SmeInt8"/>) or the AMX
/// kernel of Intel Xeon 4th gen+ (#2036, <see cref="AmxGemm"/>). Where one is available it takes the place of the Accelerate share
/// (<c>DynamicInt8MatMulOp.Accelerate.cs</c>). From <see cref="NativeMinRows"/> rows the first <see cref="NativeShare"/> percent of the
/// columns (a multiple of <see cref="NativeInt8.Block"/>) run on the kernel, int8 codes times int8 codes summed in int32 over all of K, while
/// the other cores run the integer tiles on the rest: on SME one call (65 % of the columns) beside the <c>sdot</c> tiles, on AMX every
/// participant's own tile unit over all columns, split into column and row slices. Its operands are the same codes as the tiles': the
/// packing also writes each row's codes into the kernel's layout (<see cref="IntGemm.PackDynamic"/>), and the weight's first rows are packed
/// once (int8, no f32 copy). The sums are exact integers like the tiles'; converted to f32 once instead of per <see cref="IntGemm.KC"/> chunk,
/// they are bit-equal to the tiles' while every partial sum stays below 2^24 and at least as close beyond. <see cref="Finish"/> and the
/// epilogue then run over those columns as for the Accelerate share.
/// </summary>
internal sealed unsafe partial class DynamicInt8MatMulOp
{
    /// <summary>
    /// Percent of the columns on the native kernel (<c>SHARPLIGHT_CPU_INT8_SME_SHARE=n</c> / <c>SHARPLIGHT_CPU_INT8_AMX_SHARE=n</c>, 0 = the
    /// Accelerate share or the integer tiles instead; default <see cref="NativeInt8.DefaultShare"/>). Fixed per run size, never balanced by timing.
    /// </summary>
    internal static int NativeShare = FeatureToggles.ReadInt(NativeToggle("SHARE")) is { } s && s is >= 0 and <= 100 ? s : NativeInt8.DefaultShare;

    /// <summary>Rows from which a product gives the native share its columns (<c>SHARPLIGHT_CPU_INT8_SME_MIN_ROWS=n</c> / <c>_AMX_MIN_ROWS=n</c>).</summary>
    internal static int NativeMinRows = FeatureToggles.ReadInt(NativeToggle("MIN_ROWS")) is { } r && r > 0 ? r : NativeInt8.DefaultMinRows;

    /// <summary>
    /// Concurrent calls of the native share (<c>SHARPLIGHT_CPU_INT8_SME_CALLS=n</c> / <c>_AMX_CALLS=n</c>; the M6 has one SME unit per cluster,
    /// every AMX core one tile unit), or 0 for <see cref="NativeInt8.DefaultCalls"/>.
    /// </summary>
    internal static int NativeCalls = FeatureToggles.ReadInt(NativeToggle("CALLS")) is { } c && c > 0 ? c : 0;

    private readonly bool _native;

    /// <summary>The packed weight rows [0, <see cref="_wNativeRows"/>) of the native share (<see cref="NativeInt8.PackB"/>), or null.</summary>
    private sbyte* _wNative;
    private long _wNativeRows;

    /// <summary>The current run's activation codes in the native layout (written by the packing), or null when the share is not native.</summary>
    private sbyte* _nativeA;

    /// <summary>Column slices of the native share's calls (<see cref="_shareCalls"/> = column slices · row slices).</summary>
    private int _nativeColSlices;

    /// <summary>Tests: whether the last run's share ran on the native kernel.</summary>
    internal bool ShareOnNative => _shareCols > 0 && _nativeA != null;

    private static string NativeToggle(string name) => $"SHARPLIGHT_CPU_INT8_{(NativeInt8.OnAmx ? "AMX" : "SME")}_{name}";

    /// <summary>Plans the native share of this run; false leaves the share to <see cref="PlanShare"/>'s Accelerate form.</summary>
    private bool PlanNativeShare()
    {
        _nativeA = null;
        int share = NativeShare;
        long cols = _n * share / 100 / NativeInt8.Block * NativeInt8.Block;
        if (!_native || share <= 0 || _m < NativeMinRows || _m > int.MaxValue || cols <= 0)
        {
            return false;
        }

        if (_wNativeRows < cols)
        {
            FreeNativeCopy();
            _wNative = (sbyte*)Mem.Alloc(NativeInt8.PackedBytes(cols, _k), false);
            _wNativeRows = cols;
            sbyte* dst = (sbyte*)Mem.Alloc(cols * _k, false);
            try
            {
                int blockSize = Quant.BlockSize(WeightFormat.Q8_0);
                int blockBytes = Quant.BlockBytes(WeightFormat.Q8_0);
                for (long row = 0; row < cols; row++)
                {
                    for (long b = 0; b < _k / blockSize; b++)
                    {
                        Buffer.MemoryCopy(_w + row * _rowBytes + b * blockBytes + 2, dst + row * _k + b * blockSize, blockSize, blockSize);
                    }
                }

                NativeInt8.PackB(dst, _k, (int)cols, (int)_k, _wNative);
            }
            finally
            {
                Mem.Free((byte*)dst);
            }
        }

        _nativeA = (sbyte*)ThreadScratch.Get(ThreadScratch.CallerOperand, NativeInt8.PackedBytes(_m, _k));
        _shareCols = cols;
        _panel0 = (int)(cols / IntGemm.NR);
        // Every participant but one when integer tiles remain (they need a thread), all of them when the share has every column.
        int threads = CpuParallel.Threads;
        int calls = Math.Min(NativeCalls > 0 ? NativeCalls : NativeInt8.DefaultCalls, cols == _n ? threads : threads - 1);
        long colBlocks = cols / NativeInt8.Block;
        long rowBlocks = (_m + NativeInt8.Block - 1) / NativeInt8.Block;
        _nativeColSlices = (int)Math.Clamp(Math.Min(calls, colBlocks), 1, int.MaxValue);
        int rowSlices = (int)Math.Clamp(Math.Min(calls / _nativeColSlices, rowBlocks), 1, int.MaxValue);
        _shareCalls = _nativeColSlices * rowSlices;
        return true;
    }

    /// <summary>One native call over column slice and row slice <paramref name="item"/> of <see cref="_shareCalls"/>.</summary>
    private void NativeShareCall(int item)
    {
        int rowSlices = _shareCalls / _nativeColSlices;
        int colSlice = item % _nativeColSlices;
        int rowSlice = item / _nativeColSlices;
        long blocks = _shareCols / NativeInt8.Block;
        long c0 = blocks * colSlice / _nativeColSlices * NativeInt8.Block;
        long c1 = blocks * (colSlice + 1) / _nativeColSlices * NativeInt8.Block;
        long rowBlocks = (_m + NativeInt8.Block - 1) / NativeInt8.Block;
        long r0 = rowBlocks * rowSlice / rowSlices * NativeInt8.Block;
        long r1 = Math.Min(_m, rowBlocks * (rowSlice + 1) / rowSlices * NativeInt8.Block);
        if (c1 > c0 && r1 > r0)
        {
            NativeInt8.Gemm(_nativeA + r0 * NativeInt8.RowStride(_k), (int)(r1 - r0), (int)_k, _wNative, (int)c0, (int)c1,
                (float*)_y.P + r0 * _n, _n);
        }
    }

    private void FreeNativeCopy()
    {
        if (_wNative != null)
        {
            Mem.Free((byte*)_wNative);
            _wNative = null;
            _wNativeRows = 0;
        }
    }
}
