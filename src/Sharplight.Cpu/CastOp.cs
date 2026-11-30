using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Cpu;

/// <summary>Element type conversion between the plain numeric types (f32, f16, bf16, integers, bool).</summary>
internal sealed unsafe class CastOp : CpuOp
{
    private readonly TRef _x;
    private readonly TRef _y;
    private readonly Action<int> _body;
    private long _rows;
    private long _cols;
    private const long MinChunkElements = 32768;
    private long _per;
    private bool _flat;
    public override string Name => $"Cast.{_x.Type}->{_y.Type}";
    public CastOp(TRef x, TRef y)
    {
        _x = x;
        _y = y;
        _body = Body;
    }

    public override void Run(RunParameters p)
    {
        _rows = _x.Rows(p);
        _cols = _x.Cols(p);
        long n = _rows * _cols;
        if (n == 0)
        {
            return;
        }

        // A dense input is one contiguous run: split it into element ranges, so a tensor with few (or one) long rows is converted
        // in parallel too.
        _flat = _x.IsDense;
        if (_flat)
        {
            int chunks = CpuParallel.Chunks(n, MinChunkElements);
            _per = ((n + chunks - 1) / chunks + 63) & ~63L;
            CpuParallel.For((int)((n + _per - 1) / _per), _body);
            return;
        }

        int rowChunks = (int)Math.Min(_rows, CpuParallel.Chunks(n, MinChunkElements));
        _per = (_rows + rowChunks - 1) / rowChunks;
        CpuParallel.For(rowChunks, _body);
    }

    private static float Load(DataType t, byte* p, long i)
    {
        if (t == DataType.F32)
        {
            return ((float*)p)[i];
        }

        if (t == DataType.F16)
        {
            return Simd.HalfToFloat(((ushort*)p)[i]);
        }

        if (t == DataType.BF16)
        {
            return Simd.BFloatToFloat(((ushort*)p)[i]);
        }

        if (t == DataType.I32)
        {
            return ((int*)p)[i];
        }

        if (t == DataType.I64)
        {
            return ((long*)p)[i];
        }

        if (t == DataType.I8)
        {
            return ((sbyte*)p)[i];
        }

        if (t == DataType.U8)
        {
            return p[i];
        }

        if (t == DataType.Bool)
        {
            return p[i] != 0 ? 1 : 0;
        }

        throw new NotSupportedException($"Cast from {t}");
    }

    private static void Store(DataType t, byte* p, long i, float v)
    {
        if (t == DataType.F32)
        {
            ((float*)p)[i] = v;
        }
        else if (t == DataType.F16)
        {
            ((ushort*)p)[i] = Simd.FloatToHalf(v);
        }
        else if (t == DataType.BF16)
        {
            ((ushort*)p)[i] = Simd.FloatToBFloat(v);
        }
        else if (t == DataType.I32)
        {
            ((int*)p)[i] = (int)v;
        }
        else if (t == DataType.I64)
        {
            ((long*)p)[i] = (long)v;
        }
        else if (t == DataType.I8)
        {
            ((sbyte*)p)[i] = (sbyte)v;
        }
        else if (t == DataType.U8)
        {
            p[i] = (byte)v;
        }
        else if (t == DataType.Bool)
        {
            p[i] = (byte)(v != 0 ? 1 : 0);
        }
        else
        {
            throw new NotSupportedException($"Cast to {t}");
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Body(int c)
    {
        var st = _x.Type;
        var dt = _y.Type;
        if (_flat)
        {
            long n = _rows * _cols;
            long s0 = c * _per;
            long e0 = Math.Min(n, s0 + _per);
            if (e0 > s0)
            {
                Convert(st, dt, _x.P + s0 * st.BlockBytes, _y.P + s0 * dt.BlockBytes, e0 - s0);
            }

            return;
        }

        long s = c * _per;
        long e = Math.Min(_rows, s + _per);
        for (long r = s; r < e; r++)
        {
            Convert(st, dt, _x.RowPtr(r), _y.P + r * _cols * dt.BlockBytes, _cols);
        }
    }

    /// <summary>Converts <paramref name="n"/> contiguous elements.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Convert(DataType st, DataType dt, byte* src, byte* dst, long n)
    {
        if (st == dt && (st == DataType.F32 || st == DataType.I32))
        {
            Buffer.MemoryCopy(src, dst, n * 4, n * 4);
        }
        else if (st == DataType.F32 && dt == DataType.I32)
        {
            F32ToI32((float*)src, (int*)dst, n);
        }
        else if (st == DataType.I32 && dt == DataType.F32)
        {
            I32ToF32((int*)src, (float*)dst, n);
        }
        else if (st == DataType.F16 && dt == DataType.F32)
        {
            Simd.HalfToFloat((ushort*)src, (float*)dst, n);
        }
        else if (st == DataType.BF16 && dt == DataType.F32)
        {
            Simd.BFloatToFloat((ushort*)src, (float*)dst, n);
        }
        else if (st == DataType.I32 && dt == DataType.I64)
        {
            for (long i = 0; i < n; i++)
            {
                ((long*)dst)[i] = ((int*)src)[i];
            }
        }
        else if (st == DataType.I64 && dt == DataType.I32)
        {
            for (long i = 0; i < n; i++)
            {
                ((int*)dst)[i] = (int)((long*)src)[i];
            }
        }
        else
        {
            for (long i = 0; i < n; i++)
            {
                Store(dt, dst, i, Load(st, src, i));
            }
        }
    }

    /// <summary>Truncating f32 → i32 with the scalar cast's saturation (NaN → 0); the vector conversions saturate the same way.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void F32ToI32(float* src, int* dst, long n)
    {
        long i = 0;
        if (CpuIsa.Use512)
        {
            for (; i + 16 <= n; i += 16)
            {
                Vector512.ConvertToInt32(Vector512.Load(src + i)).Store(dst + i);
            }
        }
        else if (CpuIsa.Use256)
        {
            for (; i + 8 <= n; i += 8)
            {
                Vector256.ConvertToInt32(Vector256.Load(src + i)).Store(dst + i);
            }
        }
        else if (CpuIsa.Use128)
        {
            for (; i + 4 <= n; i += 4)
            {
                Vector128.ConvertToInt32(Vector128.Load(src + i)).Store(dst + i);
            }
        }

        for (; i < n; i++)
        {
            dst[i] = (int)src[i];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void I32ToF32(int* src, float* dst, long n)
    {
        long i = 0;
        if (CpuIsa.Use512)
        {
            for (; i + 16 <= n; i += 16)
            {
                Vector512.ConvertToSingle(Vector512.Load(src + i)).Store(dst + i);
            }
        }
        else if (CpuIsa.Use256)
        {
            for (; i + 8 <= n; i += 8)
            {
                Vector256.ConvertToSingle(Vector256.Load(src + i)).Store(dst + i);
            }
        }
        else if (CpuIsa.Use128)
        {
            for (; i + 4 <= n; i += 4)
            {
                Vector128.ConvertToSingle(Vector128.Load(src + i)).Store(dst + i);
            }
        }

        for (; i < n; i++)
        {
            dst[i] = src[i];
        }
    }
}
