using System.Runtime.CompilerServices;

namespace Sharplight.Cpu;

/// <summary>
/// Dense and grouped convs as GEMMs on Apple's Accelerate (<see cref="AppleBlas"/>, #1796): per image and group y [O/g, HW] = W [O/g, K] ·
/// im2col(x) [K, HW] with K in the order of the packed weights ((tap, channel) for stride-1 convs). 1x1 stride-1 convs read the input in
/// place, strided 1x1 convs its subsampled copy; others gather column chunks of im2col rows into a cache-sized scratch in parallel. The bias
/// starts each output's chain (beta = 1 on a bias-filled output, as the micro-kernel), so results equal the NEON path's; the epilogue is a
/// parallel pass afterwards.
/// </summary>
internal sealed unsafe partial class ConvOp
{
    /// <summary>Tests: false builds new ops without the Accelerate path even where <see cref="AppleBlas.Enabled"/>.</summary>
    internal static bool AccelerateAllowed = true;

    /// <summary>Bytes of one chunk of gathered im2col columns.</summary>
    private const long AccelerateChunkBytes = 8L << 20;

    // Set once by InitAccelerate (constructor).
    private bool _accelerate;
    private float* _wacc;      // [O][K] in the packed weights' K order, or null
    private AppleBlasProduct? _product;
    private Action<int>? _gatherBody;
    private Action<int>? _accEpilogueBody;
    private Action<int>? _inPlaceBody;

    // The current chunk (fields, so the parallel bodies need no closures).
    private float* _accB;
    private long _accImg;
    private int _accGroup;
    private long _accCol0;
    private long _accCols;
    private long _accPer;

    /// <summary>Constructor part: the dense weight copy (<paramref name="weights"/>, [O][K]) where <see cref="AppleBlas.Enabled"/>.</summary>
    private void InitAccelerate(float* weights)
    {
        _accelerate = AppleBlas.Enabled && AccelerateAllowed && (long)_hw * _kg <= int.MaxValue;
        if (!_accelerate)
        {
            return;
        }

        long floats = (long)_o * _kg;
        _wacc = (float*)Mem.Alloc(floats * 4, false);
        new ReadOnlySpan<float>(weights, (int)floats).CopyTo(new Span<float>(_wacc, (int)floats));
        _product = new AppleBlasProduct();
        _gatherBody = GatherBody;
        _accEpilogueBody = AccelerateEpilogueBody;
        _inPlaceBody = InPlaceBody;
    }

    /// <summary>Whether this run takes Accelerate: enough output pixels, and every chunk's product sums in order (<see cref="AppleBlas.InOrder"/>).</summary>
    private bool AccelerateRun()
    {
        if (!_accelerate || _n * _hw < ChannelsLastConvOp.AccelerateMinRows || !AppleBlas.Pays(_kg, _mg))
        {
            return false;
        }

        AccelerateChunk(out long smallest);
        return AppleBlas.InOrder(_mg, smallest, _kg);
    }

    /// <summary>Output columns per chunk (all of HW when the input is read in place), and the last chunk's.</summary>
    private long AccelerateChunk(out long smallest)
    {
        if (_direct || _subsample)
        {
            smallest = _hw;
            return _hw;
        }

        return AppleBlasProduct.EvenBlock(_hw, AccelerateChunkBytes / ((long)_kg * 4), out smallest);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RunAccelerate()
    {
        if (_subsample)
        {
            Subsample();
        }

        bool inPlace = _direct || _subsample;
        int splits = AppleBlas.Splits;
        if (inPlace && _n * _g >= splits)
        {
            // Enough (image, group) products for every concurrent call: one whole product per call.
            _accPer = (_n * _g + splits - 1) / splits;
            CpuParallel.For(splits, _inPlaceBody!);
            RunEpilogue();
            return;
        }

        long chunkCols = AccelerateChunk(out _);
        float* scratch = inPlace ? null : (float*)ThreadScratch.Get(ThreadScratch.Caller, chunkCols * _kg * 4);
        float* y = (float*)_y.P;
        for (long img = 0; img < _n; img++)
        {
            for (int g = 0; g < _g; g++)
            {
                float* w = _wacc + (long)g * _mg * _kg;
                float* bias = _bias0 == null ? null : _bias0 + (long)g * _mg;
                float* yg = y + (img * _o + (long)g * _mg) * _hw;
                for (long col0 = 0; col0 < _hw; col0 += chunkCols)
                {
                    long cols = Math.Min(chunkCols, _hw - col0);
                    float* b;
                    long ldb;
                    if (inPlace)
                    {
                        b = (_subsample ? _xsub : (float*)_x.P) + (img * _c + (long)g * _cg) * _hw + col0;
                        ldb = _hw;
                    }
                    else
                    {
                        _accB = scratch;
                        _accImg = img;
                        _accGroup = g;
                        _accCol0 = col0;
                        _accCols = cols;
                        int chunks = (int)Math.Min(_kg, CpuParallel.Threads * 2L);
                        _accPer = (_kg + chunks - 1) / chunks;
                        CpuParallel.For(chunks, _gatherBody!);
                        b = scratch;
                        ldb = cols;
                    }

                    _product!.Run(false, false, _mg, cols, _kg, w, _kg, b, ldb, yg + col0, _hw, rowBias: bias);
                }
            }
        }

        RunEpilogue();
    }

    /// <summary>The epilogue as a parallel pass over the output planes.</summary>
    private void RunEpilogue()
    {
        if (_epilogue is not null)
        {
            long rows = _n * _o;
            int chunks = (int)Math.Min(rows, CpuParallel.Threads * 4L);
            _accPer = (rows + chunks - 1) / chunks;
            CpuParallel.For(chunks, _accEpilogueBody!);
        }
    }

    /// <summary>Products [worker · per, + per) of the (image, group) products of a conv read in place, one call each, from the bias.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void InPlaceBody(int worker)
    {
        long first = worker * _accPer;
        long last = Math.Min(_n * _g, first + _accPer);
        float* src = _subsample ? _xsub : (float*)_x.P;
        for (long item = first; item < last; item++)
        {
            long img = item / _g;
            int g = (int)(item - img * _g);
            float* yg = (float*)_y.P + (img * _o + (long)g * _mg) * _hw;
            float beta = 0f;
            if (_bias0 != null)
            {
                beta = 1f;
                for (int r = 0; r < _mg; r++)
                {
                    new Span<float>(yg + (long)r * _hw, _hw).Fill(_bias0[g * _mg + r]);
                }
            }

            AppleBlas.Gemm(false, false, _mg, _hw, _kg, 1f, _wacc + (long)g * _mg * _kg, _kg, src + (img * _c + (long)g * _cg) * _hw, _hw, beta, yg, _hw);
        }
    }

    /// <summary>Strided 1x1 convs: the subsampled input for this run.</summary>
    private void Subsample()
    {
        long floats = _n * _c * _hw;
        if (floats > _xsubFloats)
        {
            Mem.Free((byte*)_xsub);
            _xsub = (float*)Mem.Alloc(floats * 4, false);
            _xsubFloats = floats;
        }

        CpuParallel.For((int)(_n * _c), _subsampleBody);
    }

    /// <summary>
    /// Gathers im2col rows [k0, k1) of chunk <paramref name="chunk"/> for the current image, group and column range: row k holds input
    /// channel c at tap (fh, fw) for every output pixel of the range, zeros for padding.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void GatherBody(int chunk)
    {
        long k0 = chunk * _accPer;
        long k1 = Math.Min(_kg, k0 + _accPer);
        int khw = _kh * _kw;
        long plane = (long)_h * _w;
        float* image = (float*)_x.P + (_accImg * _c + (long)_accGroup * _cg) * plane;
        for (long k = k0; k < k1; k++)
        {
            int c = (int)(_tapMajor ? k % _cg : k / khw);
            int r = (int)(_tapMajor ? k / _cg : k - (long)c * khw);
            int fh = r / _kw;
            int fw = r - fh * _kw;
            float* xc = image + c * plane;
            float* d = _accB + (k * _accCols);
            long pix = _accCol0;
            long end = _accCol0 + _accCols;
            while (pix < end)
            {
                int oh = (int)(pix / _wo);
                int ow = (int)(pix - (long)oh * _wo);
                int len = (int)Math.Min(_wo - ow, end - pix);
                int ih = oh * _sh - _pt + fh * _dh;
                if ((uint)ih >= (uint)_h)
                {
                    new Span<float>(d, len).Clear();
                }
                else
                {
                    CopyTaps(xc + (long)ih * _w, ow * _sw - _pl + fw * _dw, len, d);
                }

                d += len;
                pix += len;
            }
        }
    }

    /// <summary>d[t] = xr[off + t·SW] for t &lt; <paramref name="len"/>, zero where the column falls outside the input row.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void CopyTaps(float* xr, int off, int len, float* d)
    {
        int width = _w;
        if (_sw == 1)
        {
            int lo = Math.Clamp(-off, 0, len);
            int hi = Math.Clamp(width - off, lo, len);
            new Span<float>(d, lo).Clear();
            new ReadOnlySpan<float>(xr + off + lo, hi - lo).CopyTo(new Span<float>(d + lo, hi - lo));
            new Span<float>(d + hi, len - hi).Clear();
            return;
        }

        for (int t = 0; t < len; t++)
        {
            int iw = off + t * _sw;
            d[t] = (uint)iw < (uint)width ? xr[iw] : 0f;
        }
    }

    /// <summary>The epilogue of output planes (image · O + channel) of chunk <paramref name="chunk"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void AccelerateEpilogueBody(int chunk)
    {
        long first = chunk * _accPer;
        long last = Math.Min(_n * _o, first + _accPer);
        float* y = (float*)_y.P;
        for (long row = first; row < last; row++)
        {
            _epilogue!.Apply(y + row * _hw, row * _hw, _hw);
        }
    }
}
