using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// A fake-quantization chain in one pass (#1794): <c>clip(round(x / s), lo, hi)</c>, optionally times <c>d</c> — the
/// QuantizeLinear (→ DequantizeLinear) of a static QDQ file as the importer writes it (Div, Round, Clip[, Mul]) where no product absorbs
/// it. s and d are one-element run-time values. Same values as the separate ops (true division, round half to even, then the clip
/// and the product, each rounded as they are).
/// </summary>
internal sealed unsafe class FakeQuantOp : CpuOp
{
    private readonly TRef _x;
    private readonly TRef _scale;
    private readonly TRef? _dequant;
    private readonly TRef _y;
    private readonly float _lo;
    private readonly float _hi;
    private readonly Action<int> _body;
    private long _rows;
    private long _cols;
    private long _per;
    private float _s;
    private float _d;

    /// <param name="x">f32 input rows (row-contiguous).</param>
    /// <param name="scale">One-element divisor s.</param>
    /// <param name="dequant">One-element factor d of the dequantizing Mul, or null for none.</param>
    /// <param name="y">Dense output of x's shape.</param>
    /// <param name="lo">Lower clip bound.</param>
    /// <param name="hi">Upper clip bound.</param>
    public FakeQuantOp(TRef x, TRef scale, TRef? dequant, TRef y, float lo, float hi)
    {
        _x = x;
        _scale = scale;
        _dequant = dequant;
        _y = y;
        _lo = lo;
        _hi = hi;
        _body = Body;
    }

    /// <inheritdoc/>
    public override string Name => _dequant is null ? "FakeQuant" : "FakeQuant+Dequant";

    /// <inheritdoc/>
    public override void Run(RunParameters p)
    {
        _rows = _x.Rows(p);
        _cols = _x.Cols(p);
        if (_rows == 0 || _cols == 0)
        {
            return;
        }

        _s = *(float*)_scale.P;
        _d = _dequant is null ? 1f : *(float*)_dequant.P;
        int chunks = (int)Math.Min(_rows, CpuParallel.Chunks(_rows * _cols, 16384));
        _per = (_rows + chunks - 1) / chunks;
        CpuParallel.For(chunks, _body);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Body(int c)
    {
        long r0 = c * _per;
        long r1 = Math.Min(_rows, r0 + _per);
        long n = _cols;
        bool dequant = _dequant is not null;
        float s = _s;
        float d = _d;
        float lo = _lo;
        float hi = _hi;
        for (long r = r0; r < r1; r++)
        {
            float* x = _x.F(r);
            float* y = (float*)_y.P + r * n;
            long i = 0;
            if (Vector256.IsHardwareAccelerated)
            {
                var vs = Vector256.Create(s);
                var vd = Vector256.Create(d);
                var vlo = Vector256.Create(lo);
                var vhi = Vector256.Create(hi);
                for (; i + 8 <= n; i += 8)
                {
                    var q = Vector256.Min(Vector256.Max(Vector256.Round(Vector256.Load(x + i) / vs), vlo), vhi);
                    (dequant ? q * vd : q).Store(y + i);
                }
            }
            else if (Vector128.IsHardwareAccelerated)
            {
                var vs = Vector128.Create(s);
                var vd = Vector128.Create(d);
                var vlo = Vector128.Create(lo);
                var vhi = Vector128.Create(hi);
                for (; i + 4 <= n; i += 4)
                {
                    var q = Vector128.Min(Vector128.Max(Vector128.Round(Vector128.Load(x + i) / vs), vlo), vhi);
                    (dequant ? q * vd : q).Store(y + i);
                }
            }

            for (; i < n; i++)
            {
                float q = Math.Min(Math.Max(MathF.Round(x[i] / s, MidpointRounding.ToEven), lo), hi);
                y[i] = dequant ? q * d : q;
            }
        }
    }
}
