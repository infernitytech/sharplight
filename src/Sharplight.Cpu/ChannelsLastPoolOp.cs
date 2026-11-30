using System.Runtime.CompilerServices;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// 2-D max / average pooling on channels-last activations (<see cref="ChannelsLast"/>; the input may be a channels-last
/// view), vectorized over channels: each
/// output pixel takes the max or mean of its window's channel vectors. The global form (<see cref="Global"/>, a mean or
/// max over all of H and W) writes a dense [N, C] result, as a Reduce over the spatial axes does. Tasks are (image,
/// output row, channel block) triples, or (image, channel block) pairs for the global form.
/// </summary>
internal sealed unsafe partial class ChannelsLastPoolOp : CpuOp
{
    /// <summary>Tasks per thread aimed for.</summary>
    private const int TasksPerThread = 4;

    /// <summary>Largest column buffer of the separable form (floats on the stack: 32 KiB).</summary>
    private const int MaxColumnFloats = 8192;

    private readonly TRef _x;
    private readonly TRef _y;
    private readonly bool _max;
    private readonly bool _global;
    private readonly bool _includePad;
    private readonly int _c;
    /// <summary>Output pixel stride: <see cref="_c"/> (always for the global form's dense [N, C] output), or the concat's channels for an output written into a concat (#291).</summary>
    private readonly long _yps;
    private readonly int _h;
    private readonly int _w;
    private readonly int _ho;
    private readonly int _wo;
    private readonly int _kh;
    private readonly int _kw;
    private readonly int _sh;
    private readonly int _sw;
    private readonly int _pt;
    private readonly int _pl;
    private readonly int _pb;
    private readonly int _pr;
    private readonly int _dh;
    private readonly int _dw;
    private readonly long _ps;
    private readonly long _rs;
    private readonly long _is;
    private readonly Action<int> _body;
    private readonly bool _separable;
    private readonly int _colStart;
    private readonly int _colEnd;

    /// <summary>Per output row: first input row (may be negative), first and end kernel row inside the input.</summary>
    private readonly int[] _rowTaps = [];

    /// <summary>Per output column: first input column (may be negative), first and end kernel column inside the input.</summary>
    private readonly int[] _colTaps = [];

    /// <summary>Average pooling: 1 / window count per output pixel (row-major [Ho, Wo]); 0 for a window without inputs.</summary>
    private readonly float[] _scale = [];

    // per-run state
    private long _rows;
    private int _cBlocks;
    private int _cPerBlock;

    /// <summary>Windowed pooling: <paramref name="x"/> and <paramref name="y"/> channels-last.</summary>
    public ChannelsLastPoolOp(TRef x, TRef y, bool max, int[] kernel, int[] strides, int[] pads, int[] dil, bool countIncludePad)
        : this(x, y, max, false)
    {
        _ho = (int)y.Dims[2];
        _wo = (int)y.Dims[3];
        _kh = kernel[0];
        _kw = kernel[1];
        _sh = strides[0];
        _sw = strides[1];
        _pt = pads[0];
        _pl = pads[1];
        _pb = pads[2];
        _pr = pads[3];
        _dh = dil[0];
        _dw = dil[1];
        _includePad = countIncludePad;
        _rowTaps = new int[3 * _ho];
        for (int oh = 0; oh < _ho; oh++)
        {
            int hs = oh * _sh - _pt;
            _rowTaps[3 * oh] = hs;
            _rowTaps[3 * oh + 1] = hs >= 0 ? 0 : (-hs + _dh - 1) / _dh;
            _rowTaps[3 * oh + 2] = Math.Min(_kh, _h - 1 - hs < 0 ? 0 : (_h - 1 - hs) / _dh + 1);
        }

        _colTaps = new int[3 * _wo];
        for (int ow = 0; ow < _wo; ow++)
        {
            int ws = ow * _sw - _pl;
            _colTaps[3 * ow] = ws;
            _colTaps[3 * ow + 1] = ws >= 0 ? 0 : (-ws + _dw - 1) / _dw;
            _colTaps[3 * ow + 2] = Math.Min(_kw, _w - 1 - ws < 0 ? 0 : (_w - 1 - ws) / _dw + 1);
        }

        if (!max)
        {
            _scale = new float[(long)_ho * _wo];
            for (int oh = 0; oh < _ho; oh++)
            {
                for (int ow = 0; ow < _wo; ow++)
                {
                    long cnt = Count(_rowTaps[3 * oh], _colTaps[3 * ow], _rowTaps[3 * oh + 1], _rowTaps[3 * oh + 2], _colTaps[3 * ow + 1], _colTaps[3 * ow + 2]);
                    _scale[(long)oh * _wo + ow] = cnt > 0 ? 1f / cnt : 0f;
                }
            }
        }

        if (_wo > 0)
        {
            // Input columns some window of a row reads, and the vector loads per output row either way.
            _colStart = Math.Max(0, -_pl);
            _colEnd = Math.Min(_w, (_wo - 1) * _sw - _pl + (_kw - 1) * _dw + 1);
            long direct = (long)_wo * _kh * _kw;
            long separable = (long)Math.Max(0, _colEnd - _colStart) * _kh + (long)_wo * _kw;
            _separable = _colEnd > _colStart && separable < direct && !DiagnosticSwitches.NoPoolSeparable;
        }
    }

    private ChannelsLastPoolOp(TRef x, TRef y, bool max, bool global)
    {
        _x = x;
        _y = y;
        _max = max;
        _global = global;
        _c = (int)x.Dims[1];
        _yps = global ? _c : ChannelsLast.OutputPixelStride(y);
        _h = (int)x.Dims[2];
        _w = (int)x.Dims[3];
        _ps = ChannelsLast.PixelStride(x);
        _rs = ChannelsLast.RowStride(x);
        _is = ChannelsLast.ImageStride(x);
        _ho = 1;
        _wo = 1;
        _body = Body;
    }

    /// <inheritdoc />
    public override string Name => (_global ? "Pool.cl.global" : "Pool.cl") + (_max ? ".max" : ".avg");

    /// <inheritdoc />
    public override string Detail => _global
        ? $"{_c}x{_h}x{_w} tasks {_rows}x{_cBlocks}"
        : $"{_c}x{_h}x{_w} k{_kh}x{_kw}s{_sh} ps {_ps}{(_separable ? " separable" : "")} tasks {_rows}x{_cBlocks}";

    /// <summary>Mean (or max) of channels-last <paramref name="x"/> over H and W into dense <paramref name="y"/> ([N, C, 1, 1] or [N, C]).</summary>
    public static ChannelsLastPoolOp Global(TRef x, TRef y, bool max) => new(x, y, max, true);

    /// <inheritdoc />
    public override void Run(RunParameters p)
    {
        long n = _x.Dim(0, p);
        _rows = n * (_global ? 1 : _ho);
        if (_rows == 0)
        {
            return;
        }

        // Channel blocks are whole four-vector groups (Channels4) of the widest tier.
        int unit = CpuIsa.Use512 ? 64 : 32;
        int groups = (_c + unit - 1) / unit;
        long want = (long)TasksPerThread * CpuParallel.Threads;
        _cBlocks = (int)Math.Clamp((want + _rows - 1) / _rows, 1, groups);
        _cPerBlock = (groups + _cBlocks - 1) / _cBlocks * unit;
        _cBlocks = (_c + _cPerBlock - 1) / _cPerBlock;
        CpuParallel.For((int)(_rows * _cBlocks), _body);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Body(int task)
    {
        int cb = task % _cBlocks;
        long row = task / _cBlocks;
        int c0 = cb * _cPerBlock;
        int c1 = Math.Min(_c, c0 + _cPerBlock);
        int c = c0;
        if (CpuIsa.Use512)
        {
            for (; c + 64 <= c1; c += 64)
            {
                Channels4<FloatLanes512>(row, c);
            }

            for (; c + 16 <= c1; c += 16)
            {
                Channels<FloatLanes512>(row, c);
            }
        }

        if (CpuIsa.Use256)
        {
            for (; c + 32 <= c1; c += 32)
            {
                Channels4<FloatLanes256>(row, c);
            }

            for (; c + 8 <= c1; c += 8)
            {
                Channels<FloatLanes256>(row, c);
            }
        }
        else if (CpuIsa.Use128)
        {
            for (; c + 32 <= c1; c += 32)
            {
                Channels4<FloatLanes128x2>(row, c);
            }

            for (; c + 8 <= c1; c += 8)
            {
                Channels<FloatLanes128x2>(row, c);
            }
        }

        for (; c < c1; c++)
        {
            ScalarChannel(row, c);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    [SkipLocalsInit]
    private void Channels<TL>(long row, int c) where TL : struct, IFloatLanes<TL>
    {
        long cs = _yps;
        float* x = (float*)_x.P;
        if (_global)
        {
            float* xp = x + row * _is + c;
            long pixels = (long)_h * _w;
            var acc = _max ? TL.Broadcast(float.NegativeInfinity) : TL.Zero;
            for (int ih = 0; ih < _h; ih++)
            {
                float* xr = xp + ih * _rs;
                for (int iw = 0; iw < _w; iw++)
                {
                    var v = TL.Load(xr + iw * _ps);
                    acc = _max ? TL.MaxNative(v, acc) : TL.Add(acc, v);
                }
            }

            TL.Store(_max ? acc : TL.Multiply(acc, TL.Broadcast(1f / pixels)), (float*)_y.P + row * cs + c);
            return;
        }

        if (_separable && (long)(_colEnd - _colStart) * TL.Count <= MaxColumnFloats)
        {
            float* cols = stackalloc float[(_colEnd - _colStart) * TL.Count];
            Separable<TL>(row, c, cols);
            return;
        }

        long n = row / _ho;
        int oh = (int)(row - n * _ho);
        bool max = _max;
        int hs = _rowTaps[3 * oh];
        int fh0 = _rowTaps[3 * oh + 1];
        int fh1 = _rowTaps[3 * oh + 2];
        long ps = _ps;
        long dws = _dw * ps;
        long drs = _dh * _rs;
        int wo = _wo;
        float* xn = x + n * _is + c + (long)hs * _rs;
        float* yr = (float*)_y.P + (n * _ho + oh) * wo * cs + c;
        var empty = max ? TL.Broadcast(float.NegativeInfinity) : TL.Zero;
        fixed (int* ct = _colTaps)
        fixed (float* scale = _scale)
        {
            float* sr = scale + (long)oh * wo;
            for (int ow = 0; ow < wo; ow++)
            {
                int ws = ct[3 * ow];
                int fw0 = ct[3 * ow + 1];
                int fw1 = ct[3 * ow + 2];
                var acc = empty;
                float* r = xn + fh0 * drs + ws * ps + fw0 * dws;
                for (int fh = fh0; fh < fh1; fh++)
                {
                    float* rp = r;
                    for (int fw = fw0; fw < fw1; fw++)
                    {
                        var v = TL.Load(rp);
                        acc = max ? TL.MaxNative(v, acc) : TL.Add(acc, v);
                        rp += dws;
                    }

                    r += drs;
                }

                if (!max)
                {
                    acc = TL.Multiply(acc, TL.Broadcast(sr[ow]));
                }

                TL.Store(acc, yr + ow * cs);
            }
        }
    }

    /// <summary>
    /// One output row of one channel vector in two passes: the max / sum of the window's input rows for every input column
    /// the row reads (into <paramref name="cols"/>, on the stack), then the window's columns of those. Taken when that reads
    /// fewer vectors than the direct window loop (stride-1 windows: 2k instead of k² loads per output pixel).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Separable<TL>(long row, int c, float* cols) where TL : struct, IFloatLanes<TL>
    {
        bool max = _max;
        int lanes = TL.Count;
        long n = row / _ho;
        int oh = (int)(row - n * _ho);
        int hs = _rowTaps[3 * oh];
        int fh0 = _rowTaps[3 * oh + 1];
        int fh1 = _rowTaps[3 * oh + 2];
        int colStart = _colStart;
        int colEnd = _colEnd;
        long ps = _ps;
        long rs = _rs * _dh;
        var empty = max ? TL.Broadcast(float.NegativeInfinity) : TL.Zero;
        float* x0 = (float*)_x.P + n * _is + c + (long)(hs + fh0 * _dh) * _rs;
        for (int iw = colStart; iw < colEnd; iw++)
        {
            float* xp = x0 + iw * ps;
            var acc = empty;
            for (int fh = fh0; fh < fh1; fh++)
            {
                var v = TL.Load(xp);
                acc = max ? TL.MaxNative(v, acc) : TL.Add(acc, v);
                xp += rs;
            }

            TL.Store(acc, cols + (iw - colStart) * lanes);
        }

        long cs = _yps;
        int wo = _wo;
        long step = (long)_dw * lanes;
        float* yr = (float*)_y.P + (n * _ho + oh) * wo * cs + c;
        fixed (int* ct = _colTaps)
        fixed (float* scale = _scale)
        {
            float* sr = scale + (long)oh * wo;
            for (int ow = 0; ow < wo; ow++)
            {
                int ws = ct[3 * ow];
                int fw0 = ct[3 * ow + 1];
                int fw1 = ct[3 * ow + 2];
                var acc = empty;
                float* cp = cols + (ws + fw0 * _dw - colStart) * lanes;
                for (int fw = fw0; fw < fw1; fw++)
                {
                    var v = TL.Load(cp);
                    acc = max ? TL.MaxNative(v, acc) : TL.Add(acc, v);
                    cp += step;
                }

                if (!max)
                {
                    acc = TL.Multiply(acc, TL.Broadcast(sr[ow]));
                }

                TL.Store(acc, yr + ow * cs);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ScalarChannel(long row, int c)
    {
        long cs = _yps;
        float* x = (float*)_x.P;
        if (_global)
        {
            float* xp = x + row * _is + c;
            long pixels = (long)_h * _w;
            float acc = _max ? float.NegativeInfinity : 0f;
            for (int ih = 0; ih < _h; ih++)
            {
                for (int iw = 0; iw < _w; iw++)
                {
                    float v = xp[ih * _rs + iw * _ps];
                    acc = _max ? float.MaxNative(v, acc) : acc + v;
                }
            }

            ((float*)_y.P)[row * cs + c] = _max ? acc : acc / pixels;
            return;
        }

        long n = row / _ho;
        int oh = (int)(row - n * _ho);
        int hs = oh * _sh - _pt;
        int fh0 = hs >= 0 ? 0 : (-hs + _dh - 1) / _dh;
        int fh1 = Math.Min(_kh, _h - 1 - hs < 0 ? 0 : (_h - 1 - hs) / _dh + 1);
        float* xn = x + n * _is + c;
        float* yr = (float*)_y.P + (n * _ho + oh) * _wo * cs + c;
        for (int ow = 0; ow < _wo; ow++)
        {
            int ws = ow * _sw - _pl;
            int fw0 = ws >= 0 ? 0 : (-ws + _dw - 1) / _dw;
            int fw1 = Math.Min(_kw, _w - 1 - ws < 0 ? 0 : (_w - 1 - ws) / _dw + 1);
            float acc = _max ? float.NegativeInfinity : 0f;
            for (int fh = fh0; fh < fh1; fh++)
            {
                float* r = xn + (hs + fh * _dh) * _rs + ws * _ps;
                for (int fw = fw0; fw < fw1; fw++)
                {
                    float v = r[fw * _dw * _ps];
                    acc = _max ? float.MaxNative(v, acc) : acc + v;
                }
            }

            if (!_max)
            {
                long cnt = Count(hs, ws, fh0, fh1, fw0, fw1);
                acc = cnt > 0 ? acc / cnt : 0f;
            }

            yr[ow * cs] = acc;
        }
    }

    /// <summary>The divisor of an average window (as in <see cref="PoolOp"/>).</summary>
    private long Count(int hs, int ws, int fh0, int fh1, int fw0, int fw1)
    {
        if (_includePad)
        {
            long th = Math.Min(_kh, (_h + _pb - 1 - hs) / _dh + 1);
            long tw = Math.Min(_kw, (_w + _pr - 1 - ws) / _dw + 1);
            return th * tw;
        }

        return (long)Math.Max(0, fh1 - fh0) * Math.Max(0, fw1 - fw0);
    }
}
