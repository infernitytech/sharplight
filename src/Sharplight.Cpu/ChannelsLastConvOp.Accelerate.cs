using System.Runtime.CompilerServices;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// The conv as one GEMM on Apple's Accelerate (<see cref="AppleBlas"/>, #1796): y [M pixels, O] = im2col(x) [M, K] · W [K, O] with K in the
/// micro-kernel's (tap, channel) order. 1x1 stride-1 convs over evenly spaced pixels read the input in place; others gather blocks of im2col
/// rows (each tap a contiguous run of C channels, or of KW·C on the padded copy of convs with few channels) into a cache-sized scratch in
/// parallel. The bias starts each output's chain (beta = 1 on a bias-filled output, as the micro-kernel), so results equal the NEON
/// path's; the epilogue (residual, activation, shortcut) is a parallel pass afterwards.
/// </summary>
internal sealed unsafe partial class ChannelsLastConvOp
{
    /// <summary>Tests: false builds new ops without the Accelerate path even where <see cref="AppleBlas.Enabled"/>.</summary>
    internal static bool AccelerateAllowed = true;

    /// <summary>
    /// Output pixels from which a run takes Accelerate (<c>SHARPLIGHT_CPU_ACCELERATE_CONV_MIN_ROWS</c> overrides): below it the product
    /// streams its weights, which the NEON tiles do on all cores (as <see cref="MatMulOp.AccelerateF32MinRows"/>).
    /// </summary>
    internal static int AccelerateMinRows = FeatureToggles.ReadInt("SHARPLIGHT_CPU_ACCELERATE_CONV_MIN_ROWS") is { } r && r > 0 ? r : 32;

    /// <summary>
    /// Bytes of a block's operand (gathered im2col rows, or outputs when wider): the pipeline steps' working set
    /// (<c>SHARPLIGHT_CPU_ACCELERATE_CONV_BLOCK_KB</c> overrides; benchmarks/1796.md).
    /// </summary>
    private static readonly long AccelerateBlockBytes = (FeatureToggles.ReadInt("SHARPLIGHT_CPU_ACCELERATE_CONV_BLOCK_KB") is { } kb && kb > 0 ? kb : 8192) * 1024L;

    /// <summary>Fewest rows of a block (smaller calls run the SME unit below its rate).</summary>
    private const long AccelerateMinBlockRows = 256;

    // Set once by InitAccelerate (constructor).
    private bool _accelerate;
    private float* _wacc;      // [K][O], or null
    private AppleBlasProduct? _product;
    private Action<int>? _stepBody;

    // The current pipeline step (fields, so the parallel body needs no closures).
    private float* _accA;              // two gather buffers of _accBlockRows x K, or null when x is read in place
    private long _accBlockRows;
    private long _accBlocks;
    private long _accStep;
    private int _accGemmParts;
    private int _accGatherChunks;
    private int _accEpilogueChunks;

    /// <summary>Constructor part: the [K][O] weight copy where <see cref="AppleBlas.Enabled"/>.</summary>
    private void InitAccelerate(float* wDense)
    {
        _accelerate = AppleBlas.Enabled && AccelerateAllowed;
        if (!_accelerate)
        {
            return;
        }

        int o = _o;
        int c = _c;
        int kh = _kh;
        int kw = _kw;
        long k = (long)c * kh * kw;
        _wacc = (float*)Mem.Alloc(k * o * 4, false);
        for (int oi = 0; oi < o; oi++)
        {
            for (int fh = 0; fh < kh; fh++)
            {
                for (int fw = 0; fw < kw; fw++)
                {
                    for (int ci = 0; ci < c; ci++)
                    {
                        long ki = ((long)fh * kw + fw) * c + ci;
                        _wacc[ki * o + oi] = wDense[(((long)oi * c + ci) * kh + fh) * kw + fw];
                    }
                }
            }
        }

        _product = new AppleBlasProduct();
        _stepBody = StepBody;
    }

    /// <summary>Whether this run takes Accelerate: enough pixels, and every block's product sums in order (<see cref="AppleBlas.InOrder"/>).</summary>
    private bool AccelerateRun()
    {
        if (!_accelerate || _m < AccelerateMinRows || _m > int.MaxValue || !AppleBlas.Pays(_k, _o))
        {
            return false;
        }

        AppleBlasProduct.EvenBlock(_m, AccelerateMaxBlockRows(), out long smallest);
        return AppleBlas.InOrder(smallest, _o, _k);
    }

    private long AccelerateMaxBlockRows() => Math.Max(AccelerateMinBlockRows, AccelerateBlockBytes / (Math.Max(_k, _o) * 4L));

    /// <summary>
    /// The pipeline: blocks of output pixels, and in step s one parallel loop runs the GEMM of block s (its <see cref="AppleBlasProduct"/>
    /// parts, the first items, each a <c>cblas_sgemm</c> call), the gather of block s + 1's im2col rows into the other buffer and the epilogue of
    /// block s - 1 on the remaining threads.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RunAccelerate()
    {
        bool inPlace = _kh == 1 && _kw == 1 && _sh == 1 && _sw == 1 && _pt == 0 && _pl == 0 && !_rowRuns && _ho == _h && _wo == _w
            && _xChannelsLast && _xrs == _w * _xps && (_n == 1 || _xis == _h * _xrs) && _xps <= int.MaxValue;
        _accBlockRows = AppleBlasProduct.EvenBlock(_m, AccelerateMaxBlockRows(), out _);
        _accBlocks = (_m + _accBlockRows - 1) / _accBlockRows;
        _accA = inPlace ? null : (float*)ThreadScratch.Get(ThreadScratch.Caller, 2 * _accBlockRows * _k * 4);
        int threads = CpuParallel.Threads;
        for (_accStep = inPlace ? 0 : -1; _accStep <= _accBlocks; _accStep++)
        {
            long s = _accStep;
            _accGemmParts = s >= 0 && s < _accBlocks ? PrepareBlock(s) : 0;
            int others = Math.Max(1, threads - _accGemmParts);
            _accGatherChunks = _accA != null && s + 1 < _accBlocks ? others * 2 : 0;
            _accEpilogueChunks = _epilogue is not null && s >= 1 ? others * 2 : 0;
            int items = _accGemmParts + _accGatherChunks + _accEpilogueChunks;
            if (items > 0)
            {
                CpuParallel.For(items, _stepBody!);
            }
        }
    }

    /// <summary>Prepares the GEMM of block <paramref name="block"/> and returns its parts.</summary>
    private int PrepareBlock(long block)
    {
        long m0 = block * _accBlockRows;
        long rows = Math.Min(_accBlockRows, _m - m0);
        float* a = _accA == null ? (float*)_x.P + m0 * _xps : _accA + (block & 1) * _accBlockRows * _k;
        long lda = _accA == null ? _xps : _k;
        return _product!.Prepare(false, false, rows, _o, _k, a, lda, _wacc, _o, (float*)_y.P + m0 * _ldy, _ldy, _biasPad);
    }

    /// <summary>Item <paramref name="item"/> of the current step: a GEMM part, a gather chunk of the next block or an epilogue chunk of the previous one.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void StepBody(int item)
    {
        if (item < _accGemmParts)
        {
            _product!.Part(item);
            return;
        }

        item -= _accGemmParts;
        bool gather = item < _accGatherChunks;
        int chunks = gather ? _accGatherChunks : _accEpilogueChunks;
        int chunk = gather ? item : item - _accGatherChunks;
        long block = gather ? _accStep + 1 : _accStep - 1;
        long m0 = block * _accBlockRows;
        long rows = Math.Min(_accBlockRows, _m - m0);
        long first = m0 + rows * chunk / chunks;
        long last = m0 + rows * (chunk + 1) / chunks;
        if (gather)
        {
            Gather(_accA + (block & 1) * _accBlockRows * _k - m0 * _k, first, last);
        }
        else
        {
            EpilogueRows(first, last);
        }
    }

    /// <summary>Gathers the im2col rows of output pixels [first, last) to <paramref name="dst"/> + pixel · K.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Gather(float* dst, long first, long last)
    {
        if (first >= last)
        {
            return;
        }

        long hw = (long)_ho * _wo;
        long n = first / hw;
        int r = (int)(first - n * hw);
        int oh = r / _wo;
        int ow = r - oh * _wo;
        long rowStep = (long)_dh * _wp * _c;
        for (long m = first; m < last; m++)
        {
            float* d = dst + m * _k;
            if (_rowRuns)
            {
                float* row = _xpad + ((n * _hp + oh * _sh) * _wp + (long)ow * _sw) * _c;
                for (int fh = 0; fh < _kh; fh++)
                {
                    new ReadOnlySpan<float>(row + fh * rowStep, _len).CopyTo(new Span<float>(d + (long)fh * _len, _len));
                }
            }
            else
            {
                int ih0 = oh * _sh - _pt;
                int iw0 = ow * _sw - _pl;
                float* image = (float*)_x.P + n * _xis;
                for (int fh = 0; fh < _kh; fh++)
                {
                    int ih = ih0 + fh * _dh;
                    for (int fw = 0; fw < _kw; fw++)
                    {
                        int iw = iw0 + fw * _dw;
                        var to = new Span<float>(d + ((long)fh * _kw + fw) * _c, _c);
                        if ((uint)ih < (uint)_h && (uint)iw < (uint)_w)
                        {
                            new ReadOnlySpan<float>(image + ih * _xrs + iw * _xps, _c).CopyTo(to);
                        }
                        else
                        {
                            to.Clear();
                        }
                    }
                }
            }

            if (++ow == _wo)
            {
                ow = 0;
                if (++oh == _ho)
                {
                    oh = 0;
                    n++;
                }
            }
        }
    }

    /// <summary>The epilogue of output pixels [first, last): residual and activation, then the shortcut.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void EpilogueRows(long first, long last)
    {
        float* y = (float*)_y.P;
        bool shortcut = _epilogue!.Shortcut is not null;
        for (long m = first; m < last; m++)
        {
            float* row = y + m * _ldy;
            _epilogue.Apply(row, m * _o, _o);
            if (shortcut)
            {
                _epilogue.AddShortcut(row, m, 0, _o);
            }
        }
    }
}
