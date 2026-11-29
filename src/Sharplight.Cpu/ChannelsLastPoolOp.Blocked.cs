using System.Runtime.CompilerServices;

namespace Sharplight.Cpu;

/// <summary>
/// The four-vector forms of <see cref="ChannelsLastPoolOp"/>: four adjacent channel vectors per pass, so four independent max / add
/// chains hide the vector latency (a single chain per output pixel left the loops latency-bound, #65). Per channel the values are
/// combined in the same order as by the one-vector forms, so results are bit-identical.
/// </summary>
internal sealed unsafe partial class ChannelsLastPoolOp
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    [SkipLocalsInit]
    private void Channels4<TL>(long row, int c) where TL : struct, IFloatLanes<TL>
    {
        if (_global)
        {
            Global4<TL>(row, c);
            return;
        }

        if (_separable && (long)(_colEnd - _colStart) * 4 * TL.Count <= MaxColumnFloats)
        {
            float* cols = stackalloc float[(_colEnd - _colStart) * 4 * TL.Count];
            Separable4<TL>(row, c, cols);
            return;
        }

        Direct4<TL>(row, c);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Global4<TL>(long row, int c) where TL : struct, IFloatLanes<TL>
    {
        bool max = _max;
        int l = TL.Count;
        long ps = _ps;
        float* xp = (float*)_x.P + row * _is + c;
        var empty = max ? TL.Broadcast(float.NegativeInfinity) : TL.Zero;
        var a0 = empty;
        var a1 = empty;
        var a2 = empty;
        var a3 = empty;
        for (int ih = 0; ih < _h; ih++)
        {
            float* xr = xp + ih * _rs;
            for (int iw = 0; iw < _w; iw++)
            {
                var v0 = TL.Load(xr);
                var v1 = TL.Load(xr + l);
                var v2 = TL.Load(xr + 2 * l);
                var v3 = TL.Load(xr + 3 * l);
                if (max)
                {
                    a0 = TL.MaxNative(v0, a0);
                    a1 = TL.MaxNative(v1, a1);
                    a2 = TL.MaxNative(v2, a2);
                    a3 = TL.MaxNative(v3, a3);
                }
                else
                {
                    a0 = TL.Add(a0, v0);
                    a1 = TL.Add(a1, v1);
                    a2 = TL.Add(a2, v2);
                    a3 = TL.Add(a3, v3);
                }

                xr += ps;
            }
        }

        if (!max)
        {
            var s = TL.Broadcast(1f / ((long)_h * _w));
            a0 = TL.Multiply(a0, s);
            a1 = TL.Multiply(a1, s);
            a2 = TL.Multiply(a2, s);
            a3 = TL.Multiply(a3, s);
        }

        float* y = (float*)_y.P + row * _c + c;
        TL.Store(a0, y);
        TL.Store(a1, y + l);
        TL.Store(a2, y + 2 * l);
        TL.Store(a3, y + 3 * l);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Direct4<TL>(long row, int c) where TL : struct, IFloatLanes<TL>
    {
        bool max = _max;
        int l = TL.Count;
        long n = row / _ho;
        int oh = (int)(row - n * _ho);
        int hs = _rowTaps[3 * oh];
        int fh0 = _rowTaps[3 * oh + 1];
        int fh1 = _rowTaps[3 * oh + 2];
        long ps = _ps;
        long dws = _dw * ps;
        long drs = _dh * _rs;
        long cs = _yps;
        int wo = _wo;
        float* xn = (float*)_x.P + n * _is + c + (long)hs * _rs;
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
                var a0 = empty;
                var a1 = empty;
                var a2 = empty;
                var a3 = empty;
                float* r = xn + fh0 * drs + ws * ps + fw0 * dws;
                for (int fh = fh0; fh < fh1; fh++)
                {
                    float* rp = r;
                    for (int fw = fw0; fw < fw1; fw++)
                    {
                        var v0 = TL.Load(rp);
                        var v1 = TL.Load(rp + l);
                        var v2 = TL.Load(rp + 2 * l);
                        var v3 = TL.Load(rp + 3 * l);
                        if (max)
                        {
                            a0 = TL.MaxNative(v0, a0);
                            a1 = TL.MaxNative(v1, a1);
                            a2 = TL.MaxNative(v2, a2);
                            a3 = TL.MaxNative(v3, a3);
                        }
                        else
                        {
                            a0 = TL.Add(a0, v0);
                            a1 = TL.Add(a1, v1);
                            a2 = TL.Add(a2, v2);
                            a3 = TL.Add(a3, v3);
                        }

                        rp += dws;
                    }

                    r += drs;
                }

                if (!max)
                {
                    var s = TL.Broadcast(sr[ow]);
                    a0 = TL.Multiply(a0, s);
                    a1 = TL.Multiply(a1, s);
                    a2 = TL.Multiply(a2, s);
                    a3 = TL.Multiply(a3, s);
                }

                float* y = yr + ow * cs;
                TL.Store(a0, y);
                TL.Store(a1, y + l);
                TL.Store(a2, y + 2 * l);
                TL.Store(a3, y + 3 * l);
            }
        }
    }

    /// <summary>The separable form (see <see cref="Separable{TL}"/>) of four channel vectors; <paramref name="cols"/> holds four vectors per column.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Separable4<TL>(long row, int c, float* cols) where TL : struct, IFloatLanes<TL>
    {
        bool max = _max;
        int l = TL.Count;
        long n = row / _ho;
        int oh = (int)(row - n * _ho);
        int hs = _rowTaps[3 * oh];
        int fh0 = _rowTaps[3 * oh + 1];
        int fh1 = _rowTaps[3 * oh + 2];
        int colStart = _colStart;
        int colEnd = _colEnd;
        long ps = _ps;
        long drs = _rs * _dh;
        var empty = max ? TL.Broadcast(float.NegativeInfinity) : TL.Zero;
        float* x0 = (float*)_x.P + n * _is + c + (long)(hs + fh0 * _dh) * _rs;
        float* cp = cols;
        for (int iw = colStart; iw < colEnd; iw++)
        {
            float* xp = x0 + iw * ps;
            var a0 = empty;
            var a1 = empty;
            var a2 = empty;
            var a3 = empty;
            for (int fh = fh0; fh < fh1; fh++)
            {
                var v0 = TL.Load(xp);
                var v1 = TL.Load(xp + l);
                var v2 = TL.Load(xp + 2 * l);
                var v3 = TL.Load(xp + 3 * l);
                if (max)
                {
                    a0 = TL.MaxNative(v0, a0);
                    a1 = TL.MaxNative(v1, a1);
                    a2 = TL.MaxNative(v2, a2);
                    a3 = TL.MaxNative(v3, a3);
                }
                else
                {
                    a0 = TL.Add(a0, v0);
                    a1 = TL.Add(a1, v1);
                    a2 = TL.Add(a2, v2);
                    a3 = TL.Add(a3, v3);
                }

                xp += drs;
            }

            TL.Store(a0, cp);
            TL.Store(a1, cp + l);
            TL.Store(a2, cp + 2 * l);
            TL.Store(a3, cp + 3 * l);
            cp += 4 * l;
        }

        long cs = _yps;
        int wo = _wo;
        long step = (long)_dw * 4 * l;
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
                var a0 = empty;
                var a1 = empty;
                var a2 = empty;
                var a3 = empty;
                float* p = cols + (long)(ws + fw0 * _dw - colStart) * 4 * l;
                for (int fw = fw0; fw < fw1; fw++)
                {
                    var v0 = TL.Load(p);
                    var v1 = TL.Load(p + l);
                    var v2 = TL.Load(p + 2 * l);
                    var v3 = TL.Load(p + 3 * l);
                    if (max)
                    {
                        a0 = TL.MaxNative(v0, a0);
                        a1 = TL.MaxNative(v1, a1);
                        a2 = TL.MaxNative(v2, a2);
                        a3 = TL.MaxNative(v3, a3);
                    }
                    else
                    {
                        a0 = TL.Add(a0, v0);
                        a1 = TL.Add(a1, v1);
                        a2 = TL.Add(a2, v2);
                        a3 = TL.Add(a3, v3);
                    }

                    p += step;
                }

                if (!max)
                {
                    var s = TL.Broadcast(sr[ow]);
                    a0 = TL.Multiply(a0, s);
                    a1 = TL.Multiply(a1, s);
                    a2 = TL.Multiply(a2, s);
                    a3 = TL.Multiply(a3, s);
                }

                float* y = yr + ow * cs;
                TL.Store(a0, y);
                TL.Store(a1, y + l);
                TL.Store(a2, y + 2 * l);
                TL.Store(a3, y + 3 * l);
            }
        }
    }
}
