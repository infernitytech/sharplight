using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// The column share on the SME int8 kernel (#1803, <see cref="SmeInt8"/>): where the native library is available it takes the place of the
/// Accelerate share (<c>DynamicInt8MatMulOp.Accelerate.cs</c>). From <see cref="SmeMinRows"/> rows the first <see cref="SmeShare"/> percent of
/// the columns (a multiple of <see cref="SmeInt8.Block"/>) run as one <c>smopa</c> call on the SME unit, int8 codes times int8 codes summed in
/// int32 over all of K, while the other cores run the <c>sdot</c> tiles on the rest. Its operands are the same codes as the tiles': the
/// packing also writes each row's codes into the SME layout (<see cref="IntGemm.PackDynamic"/>), and the weight's first rows are packed once
/// (int8, no f32 copy). The sums are exact integers like the tiles'; converted to f32 once instead of per <see cref="IntGemm.KC"/> chunk, they
/// are bit-equal to the tiles' while every partial sum stays below 2^24 and at least as close beyond. <see cref="Finish"/> and the epilogue
/// then run over those columns as for the Accelerate share.
/// </summary>
internal sealed unsafe partial class DynamicInt8MatMulOp
{
    /// <summary>
    /// Percent of the columns on the SME kernel (<c>SHARPLIGHT_CPU_INT8_SME_SHARE=n</c>, 0 = the Accelerate share instead). Fixed per run
    /// size, never balanced by timing.
    /// </summary>
    internal static int SmeShare = FeatureToggles.ReadInt("SHARPLIGHT_CPU_INT8_SME_SHARE") is { } s && s is >= 0 and < 100 ? s : 65;

    /// <summary>Rows from which a product gives the SME share its columns (<c>SHARPLIGHT_CPU_INT8_SME_MIN_ROWS=n</c>).</summary>
    internal static int SmeMinRows = FeatureToggles.ReadInt("SHARPLIGHT_CPU_INT8_SME_MIN_ROWS") is { } r && r > 0 ? r : 32;

    /// <summary>Concurrent SME calls of the share (<c>SHARPLIGHT_CPU_INT8_SME_CALLS=n</c>; the M6 has one SME unit per cluster).</summary>
    internal static int SmeCalls = FeatureToggles.ReadInt("SHARPLIGHT_CPU_INT8_SME_CALLS") is { } c && c > 0 ? c : 1;

    private readonly bool _sme;

    /// <summary>The packed weight rows [0, <see cref="_wSmeRows"/>) of the SME share (<see cref="SmeInt8.PackB"/>), or null.</summary>
    private sbyte* _wSme;
    private long _wSmeRows;

    /// <summary>The current run's activation codes in the SME layout (written by the packing), or null when the share is not on SME.</summary>
    private sbyte* _smeA;

    /// <summary>Tests: whether the last run's share ran on the SME kernel.</summary>
    internal bool ShareOnSme => _shareCols > 0 && _smeA != null;

    /// <summary>Plans the SME share of this run; false leaves the share to <see cref="PlanShare"/>'s Accelerate form.</summary>
    private bool PlanSmeShare()
    {
        _smeA = null;
        int share = SmeShare;
        long cols = _n * share / 100 / SmeInt8.Block * SmeInt8.Block;
        if (!_sme || share <= 0 || _m < SmeMinRows || _m > int.MaxValue || cols <= 0)
        {
            return false;
        }

        if (_wSmeRows < cols)
        {
            FreeSmeCopy();
            _wSme = (sbyte*)Mem.Alloc(SmeInt8.PackedBytes(cols, _k), false);
            _wSmeRows = cols;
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

                SmeInt8.PackB(dst, _k, (int)cols, (int)_k, _wSme);
            }
            finally
            {
                Mem.Free((byte*)dst);
            }
        }

        _smeA = (sbyte*)ThreadScratch.Get(ThreadScratch.CallerOperand, SmeInt8.PackedBytes(_m, _k));
        _shareCols = cols;
        _panel0 = (int)(cols / IntGemm.NR);
        _shareCalls = (int)Math.Clamp(Math.Min(SmeCalls, CpuParallel.Threads - 1), 1, Math.Max(1, cols / SmeInt8.Block));
        return true;
    }

    /// <summary>One SME call over the share's columns of slice <paramref name="item"/> of <see cref="_shareCalls"/>.</summary>
    private void SmeShareCall(int item)
    {
        long blocks = _shareCols / SmeInt8.Block;
        long c0 = blocks * item / _shareCalls * SmeInt8.Block;
        long c1 = blocks * (item + 1) / _shareCalls * SmeInt8.Block;
        if (c1 > c0)
        {
            SmeInt8.Gemm(_smeA, (int)_m, (int)_k, _wSme, (int)c0, (int)c1, (float*)_y.P, _n);
        }
    }

    private void FreeSmeCopy()
    {
        if (_wSme != null)
        {
            Mem.Free((byte*)_wSme);
            _wSme = null;
            _wSmeRows = 0;
        }
    }
}
