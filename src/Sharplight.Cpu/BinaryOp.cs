using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>Broadcasting binary elementwise op over f32 (comparisons and logical ops produce 0/1 values).</summary>
internal sealed unsafe class BinaryOp : CpuOp
{
    private readonly BinaryKind _kind;
    private readonly bool _fmod;
    private readonly TRef _a;
    private readonly TRef _b;
    private readonly TRef _y;
    private readonly long[] _sa, _sb; // broadcast strides aligned to output rank
    private readonly bool _yDense;     // otherwise rows at the output's strides (a channel range of a concat, #291; unit last stride)
    private readonly Action<int> _body;
    private RunParameters _p = null!;
    private long _outer;
    private long _perChunk;
    private long _l;
    private int _top; // highest dim index still walked per row; dims above it up to rank-1 are merged into the row
    public override string Name => "Binary." + _kind;

    /// <inheritdoc />
    public override string Detail => $"{Layout.Describe(_a)} {Layout.Describe(_b)} > {Layout.Describe(_y)}";

    public BinaryOp(BinaryKind kind, TRef a, TRef b, TRef y, bool fmod = false)
    {
        _fmod = fmod;
        _kind = kind;
        _a = a;
        _b = b;
        _y = y;
        _body = Body;
        _sa = Align(a, y);
        _sb = Align(b, y);
        _yDense = y.IsDense;
        if (!_yDense && !y.LastContiguous)
        {
            throw new ArgumentException("Strided outputs need contiguous rows.", nameof(y));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long[] Align(TRef t, TRef y)
    {
        int r = y.Rank;
        var s = new long[r];
        for (int k = 0; k < r; k++)
        {
            int ik = k - (r - t.Rank);
            if (ik < 0)
            {
                s[k] = 0;
            }
            else if (t.Dims[ik] == 1 && !(ik == 0 && t.Sym is not null))
            {
                s[k] = 0;
            }
            else
            {
                s[k] = t.Strides[ik];
            }
        }
        return s;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public override void Run(RunParameters p)
    {
        _p = p;
        long total = _y.Elements(p);
        if (total == 0)
        {
            return;
        }

        int rank = _y.Rank;
        if (rank == 0)
        {
            // Rank-0 operands (a full reduction without keepdims) have no stride entries.
            Apply(_kind, (float*)_a.P, 0, (float*)_b.P, 0, (float*)_y.P, 1, _fmod);
            return;
        }

        _l = _y.Cols(p);
        _top = rank - 2;
        long sa = _sa[rank - 1];
        long sb = _sb[rank - 1];

        // Strided (transposed) operands run scalar gathers: use smaller chunks so more threads share them.
        int chunks = CpuParallel.Chunks(total, sa is 0 or 1 && sb is 0 or 1 ? 32768 : 4096);

        // Merge trailing dims into one long row while both operands stay linear over them and enough rows remain for the
        // chunks (short rows like NCHW's W would otherwise pay the per-row index math for a handful of elements).
        while (_top >= 1)
        {
            long d = _y.Dims[_top];
            long merged = _l * d;
            if (_sa[_top] != sa * _l || _sb[_top] != sb * _l || (!_yDense && _y.Strides[_top] != _l) || total / merged < chunks)
            {
                break;
            }
            _l = merged;
            _top--;
        }
        _outer = total / _l;
        chunks = (int)Math.Min(chunks, _outer);
        _perChunk = (_outer + chunks - 1) / chunks;
        CpuParallel.For(chunks, _body);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Body(int c)
    {
        long s = c * _perChunk;
        long e = Math.Min(_outer, s + _perChunk);
        if (s >= e)
        {
            return;
        }
        int rank = _y.Rank;
        int top = _top;
        long l = _l;
        long sa = _sa[rank - 1];
        long sb = _sb[rank - 1];
        long[] dims = _y.Dims;
        long[] ys = _y.Strides;
        long[] sak = _sa;
        long[] sbk = _sb;

        // Decompose the chunk's first row once, then step the walked dims like an odometer (#310): short rows at pixel
        // strides (a channels-last concat slice, 16 of 48 floats per pixel) no longer pay two 64-bit divisions per row.
        Span<long> ix = stackalloc long[Math.Max(top + 1, 1)];
        long ao = 0;
        long bo = 0;
        long yo = 0;
        long rr = s;
        for (int k = top; k >= 1; k--)
        {
            long d = dims[k];
            long q = rr / d;
            long i = rr - q * d;
            rr = q;
            ix[k] = i;
            ao += i * sak[k];
            bo += i * sbk[k];
            yo += i * ys[k];
        }
        if (rank >= 2)
        {
            ix[0] = rr;
            ao += rr * sak[0];
            bo += rr * sbk[0];
            yo += rr * ys[0];
        }
        float* a = (float*)_a.P;
        float* b = (float*)_b.P;
        float* y = (float*)_y.P;
        BinaryKind kind = _kind;
        bool fmod = _fmod;
        bool yDense = _yDense;
        for (long r = s; ; )
        {
            Apply(kind, a + ao, sa, b + bo, sb, y + (yDense ? r * l : yo), l, fmod);
            if (++r >= e)
            {
                break;
            }
            // Carry from the innermost walked dim; dim 0 never wraps inside the output.
            int k = top;
            while (true)
            {
                ao += sak[k];
                bo += sbk[k];
                yo += ys[k];
                if (k == 0 || ++ix[k] < dims[k])
                {
                    break;
                }
                ix[k] = 0;
                ao -= dims[k] * sak[k];
                bo -= dims[k] * sbk[k];
                yo -= dims[k] * ys[k];
                k--;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Apply(BinaryKind k, float* a, long sa, float* b, long sb, float* y, long n, bool fmod)
    {
        long i = 0;
        if (k >= BinaryKind.Mod)
        {
            for (; i < n; i++)
            {
                y[i] = OpS2(k, a[i * sa], b[i * sb], fmod);
            }

            return;
        }
        if (k == BinaryKind.Pow)
        {
            if (sb == 0)
            {
                float e = *b;
                if (e == 2f)
                {
                    for (; i < n; i++)
                    {
                        float v = a[i * sa];
                        y[i] = v * v;
                    }
                }
                else if (e == 1f) { for (; i < n; i++)
                    {
                        y[i] = a[i * sa];
                    }
                }
                else if (e == 0.5f) { for (; i < n; i++)
                    {
                        y[i] = MathF.Sqrt(a[i * sa]);
                    }
                }
                else if (e == 3f)
                {
                    for (; i < n; i++)
                    {
                        float v = a[i * sa];
                        y[i] = v * v * v;
                    }
                }
                else
                {
                    for (; i < n; i++)
                    {
                        y[i] = MathF.Pow(a[i * sa], e);
                    }
                }
            }
            else
            {
                for (; i < n; i++)
                {
                    y[i] = MathF.Pow(a[i * sa], b[i * sb]);
                }
            }

            return;
        }
        if (CpuIsa.Use512 && (sa == 1 || sa == 0) && (sb == 1 || sb == 0) && (sa | sb) != 0)
        {
            if (sa == 1 && sb == 1)
            {
                for (; i + 16 <= n; i += 16)
                {
                    Op(k, Vector512.Load(a + i), Vector512.Load(b + i)).Store(y + i);
                }
            }
            else if (sa == 1)
            {
                var bv = Vector512.Create(*b);
                for (; i + 16 <= n; i += 16)
                {
                    Op(k, Vector512.Load(a + i), bv).Store(y + i);
                }
            }
            else
            {
                var av = Vector512.Create(*a);
                for (; i + 16 <= n; i += 16)
                {
                    Op(k, av, Vector512.Load(b + i)).Store(y + i);
                }
            }
        }
        if (CpuIsa.Use256 && (sa == 1 || sa == 0) && (sb == 1 || sb == 0))
        {
            if (sa == 1 && sb == 1)
            {
                for (; i + 8 <= n; i += 8)
                {
                    Op(k, Vector256.Load(a + i), Vector256.Load(b + i)).Store(y + i);
                }
            }
            else if (sa == 1)
            {
                var bv = Vector256.Create(*b);
                for (; i + 8 <= n; i += 8)
                {
                    Op(k, Vector256.Load(a + i), bv).Store(y + i);
                }
            }
            else if (sb == 1)
            {
                var av = Vector256.Create(*a);
                for (; i + 8 <= n; i += 8)
                {
                    Op(k, av, Vector256.Load(b + i)).Store(y + i);
                }
            }
            else
            {
                float v = OpS(k, *a, *b);
                for (; i < n; i++)
                {
                    y[i] = v;
                }
            }
        }
        // Arm64: the same exact element-wise ops on 128-bit NEON vectors (Vector256 is not accelerated there).
        if (CpuIsa.UseNeon && (sa == 1 || sa == 0) && (sb == 1 || sb == 0) && (sa | sb) != 0)
        {
            var av = Vector128.Create(*a);
            var bv = Vector128.Create(*b);
            for (; i + 4 <= n; i += 4)
            {
                Op(k, sa == 1 ? Vector128.Load(a + i) : av, sb == 1 ? Vector128.Load(b + i) : bv).Store(y + i);
            }
        }

        for (; i < n; i++)
        {
            y[i] = OpS(k, a[i * sa], b[i * sb]);
        }
    }

    // Inlined into Apply (AggressiveOptimization, so no PGO to make the inliner take them): as calls they ran at tier 0 per vector /
    // element for the first few dozen runs of a process (#884, benchmarks §301.2).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Op(BinaryKind k, Vector128<float> a, Vector128<float> b) => k switch
    {
        BinaryKind.Add => a + b,
        BinaryKind.Sub => a - b,
        BinaryKind.Mul => a * b,
        BinaryKind.Div => a / b,
        BinaryKind.Max => Vector128.Max(a, b),
        _ => Vector128.Min(a, b),
    };

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Op(BinaryKind k, Vector256<float> a, Vector256<float> b) => k switch
    {
        BinaryKind.Add => a + b,
        BinaryKind.Sub => a - b,
        BinaryKind.Mul => a * b,
        BinaryKind.Div => a / b,
        BinaryKind.Max => Vector256.Max(a, b),
        _ => Vector256.Min(a, b),
    };

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> Op(BinaryKind k, Vector512<float> a, Vector512<float> b) => k switch
    {
        BinaryKind.Add => a + b,
        BinaryKind.Sub => a - b,
        BinaryKind.Mul => a * b,
        BinaryKind.Div => a / b,
        BinaryKind.Max => Vector512.Max(a, b),
        _ => Vector512.Min(a, b),
    };

    private static float OpS2(BinaryKind k, float a, float b, bool fmod)
    {
        switch (k)
        {
            case BinaryKind.Mod:
            {
                float r = a % b; // C fmod (sign of dividend)
                if (!fmod && r != 0 && (r < 0) != (b < 0))
                    {
                        r += b;
                    }

                    return r;
            }
            case BinaryKind.PRelu:
                return a < 0 ? a * b : a;
            case BinaryKind.Equal:
                return a == b ? 1f : 0f;
            case BinaryKind.NotEqual:
                return a != b ? 1f : 0f;
            case BinaryKind.Less:
                return a < b ? 1f : 0f;
            case BinaryKind.LessEqual:
                return a <= b ? 1f : 0f;
            case BinaryKind.Greater:
                return a > b ? 1f : 0f;
            case BinaryKind.GreaterEqual:
                return a >= b ? 1f : 0f;
            case BinaryKind.And:
                return a != 0 && b != 0 ? 1f : 0f;
            case BinaryKind.Or:
                return a != 0 || b != 0 ? 1f : 0f;
            case BinaryKind.Atan2:
                return MathF.Atan2(a, b);
            default:
                return (a != 0) != (b != 0) ? 1f : 0f;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float OpS(BinaryKind k, float a, float b) => k switch
    {
        BinaryKind.Add => a + b,
        BinaryKind.Sub => a - b,
        BinaryKind.Mul => a * b,
        BinaryKind.Div => a / b,
        BinaryKind.Max => MathF.Max(a, b),
        BinaryKind.Pow => MathF.Pow(a, b),
        _ => MathF.Min(a, b),
    };
}
