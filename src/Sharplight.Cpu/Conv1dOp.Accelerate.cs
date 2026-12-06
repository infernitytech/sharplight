using System.Runtime.CompilerServices;

namespace Sharplight.Cpu;

/// <summary>
/// The im2col GEMM on Apple's Accelerate (<see cref="AppleBlas"/>, #1796): per block of output positions y [rows, O] = im2col [rows, K·C] ·
/// wpack [K·C, O]. Blocks whose taps all fall inside the signal with dilation 1 and stride ≥ K read the input in place (row stride stride·C; cblas exits the
/// process on a leading dimension below the row length, so overlapping rows cannot be read in place); others gather
/// their rows (zeros for padding) into the block scratch in parallel. The bias is added after the products like the NEON tiles do, then the
/// epilogue, in one parallel pass, so results equal the NEON path's.
/// </summary>
internal sealed unsafe partial class Conv1dOp
{
    /// <summary>Tests: false builds new ops without the Accelerate path even where <see cref="AppleBlas.Enabled"/>.</summary>
    internal static bool AccelerateAllowed = true;

    /// <summary>Output positions from which a run takes Accelerate (as <see cref="ChannelsLastConvOp.AccelerateMinRows"/>).</summary>
    internal static int AccelerateMinRows => ChannelsLastConvOp.AccelerateMinRows;

    private readonly bool _accelerate;
    private readonly AppleBlasProduct? _product;
    private readonly Action<int>? _gatherBody;
    private readonly Action<int>? _finishBody;
    private long _accPer;

    /// <summary>Whether this run takes Accelerate: enough output positions, and every block's product sums in order (<see cref="AppleBlas.InOrder"/>).</summary>
    private bool AccelerateRun()
    {
        long depth = _w.Dims[1] * _w.Dims[2];
        if (!_accelerate || _tout < AccelerateMinRows || !AppleBlas.Pays(depth, _w.Dims[0]))
        {
            return false;
        }

        AppleBlasProduct.EvenBlock(_tout, BlockFloats / depth, out long smallest);
        return AppleBlas.InOrder(smallest, _w.Dims[0], depth);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RunAccelerate()
    {
        long outputs = _w.Dims[0];
        long channels = _w.Dims[1];
        long taps = _w.Dims[2];
        long depth = channels * taps;
        _blockRows = AppleBlasProduct.EvenBlock(_tout, BlockFloats / depth, out _);
        _apack = (float*)ThreadScratch.Get(ThreadScratch.Caller, _blockRows * depth * 4);
        float* y = (float*)_y.P;
        for (_t0 = 0; _t0 < _tout; _t0 += _blockRows)
        {
            _rows = Math.Min(_blockRows, _tout - _t0);
            _src = (float*)_x.P;
            if (_inputActivation is not null)
            {
                ActivateBlock();
            }

            long firstSource = (_t0 * _stride) - _padLeft;
            long lastSource = ((_t0 + _rows - 1) * _stride) - _padLeft + ((taps - 1) * _dilation);
            float* a;
            long lda;
            if ((_dilation == 1 || taps == 1) && _stride >= taps && firstSource >= 0 && lastSource < _tin && _stride * channels <= int.MaxValue)
            {
                a = _src + (firstSource * channels);
                lda = _stride * channels;
            }
            else
            {
                int chunks = (int)Math.Min(_rows, CpuParallel.Threads * 2L);
                _accPer = (_rows + chunks - 1) / chunks;
                CpuParallel.For(chunks, _gatherBody!);
                a = _apack;
                lda = depth;
            }

            _product!.Run(false, false, _rows, outputs, depth, a, lda, _wpack, outputs, y + (_t0 * outputs), outputs);
        }

        if (_bias is not null || _epilogue is not null)
        {
            int chunks = (int)Math.Min(_tout, CpuParallel.Threads * 4L);
            _accPer = (_tout + chunks - 1) / chunks;
            CpuParallel.For(chunks, _finishBody!);
        }
    }

    /// <summary>Gathers the im2col rows of chunk <paramref name="chunk"/> of the current block: row t holds tap k's input row at [k·C, (k + 1)·C).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void GatherBody(int chunk)
    {
        long channels = _w.Dims[1];
        long taps = _w.Dims[2];
        long depth = channels * taps;
        long first = chunk * _accPer;
        long last = Math.Min(_rows, first + _accPer);
        for (long i = first; i < last; i++)
        {
            float* d = _apack + (i * depth);
            for (long k = 0; k < taps; k++)
            {
                long ti = Source(_t0 + i, k);
                var dst = new Span<float>(d + (k * channels), (int)channels);
                if (ti < 0)
                {
                    dst.Clear();
                }
                else
                {
                    new ReadOnlySpan<float>(_src + (ti * channels), (int)channels).CopyTo(dst);
                }
            }
        }
    }

    /// <summary>Bias and epilogue of the output rows of chunk <paramref name="chunk"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void FinishBody(int chunk)
    {
        long outputs = _w.Dims[0];
        long first = chunk * _accPer;
        long last = Math.Min(_tout, first + _accPer);
        float* y = (float*)_y.P;
        float* bias = _bias is null ? null : (float*)_bias.P;
        for (long t = first; t < last; t++)
        {
            float* yr = y + (t * outputs);
            if (bias != null)
            {
                for (long o = 0; o < outputs; o++)
                {
                    yr[o] += bias[o];
                }
            }

            _epilogue?.Apply(yr, t * outputs, outputs);
        }
    }
}
