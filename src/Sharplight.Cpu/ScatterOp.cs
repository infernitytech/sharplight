using System.Numerics;
using System.Runtime.CompilerServices;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Cpu;

/// <summary>
/// ScatterElements / ScatterND on f32, i32 or i64 data; duplicate indices resolve in index order. ScatterElements runs in parallel:
/// two updates can only hit the same output element when they share every coordinate except the axis one, so the work is split over
/// the coordinates before and after the axis (never along it) and each chunk walks the axis in order, as a sequential loop would.
/// </summary>
internal sealed unsafe class ScatterOp : CpuOp
{
    private const long MinCopyChunkBytes = 1L << 20;
    private const long MinScatterChunk = 4096;
    private readonly TRef _x;
    private readonly TRef _idx;
    private readonly TRef _upd;
    private readonly TRef _y;
    private readonly int _axis;
    private readonly bool _nd;
    private readonly int _red; // 0 none 1 add 2 mul 3 max 4 min
    private readonly Action<int> _copyBody;
    private readonly Action<int> _elementsBody;
    private long _copyBytes;
    private long _copyPer;
    private long[] _yd = [];
    private long[] _ys = [];
    private long[] _id = [];
    private long _outer;
    private long _along;
    private long _inner;
    private bool _innerDense;
    private int _innerChunks;
    private long _innerPer;
    public override string Name => _nd ? "ScatterND" : "ScatterElements";

    public ScatterOp(TRef x, TRef idx, TRef upd, TRef y, int axis, bool nd, string reduction)
    {
        _x = x;
        _idx = idx;
        _upd = upd;
        _y = y;
        _axis = axis;
        _nd = nd;
        _red = reduction switch { "add" => 1, "mul" => 2, "max" => 3, "min" => 4, _ => 0 };
        _copyBody = CopyChunk;
        _elementsBody = ElementsChunk;
    }

    public override void Run(RunParameters p)
    {
        _copyBytes = _x.Elements(p) * _x.ElemSize;
        if (_x.P != _y.P)
        {
            int chunks = CpuParallel.Chunks(_copyBytes, MinCopyChunkBytes);
            _copyPer = (_copyBytes + chunks - 1) / chunks;
            CpuParallel.For(chunks, _copyBody);
        }

        if (!_nd)
        {
            RunElements(p);
            return;
        }

        if (_x.Type == DataType.F32)
        {
            ScatterNd<float>(p);
        }
        else if (_x.Type == DataType.I32)
        {
            ScatterNd<int>(p);
        }
        else
        {
            ScatterNd<long>(p);
        }
    }

    private static T Red<T>(int red, T a, T b) where T : unmanaged, INumber<T> => red switch
    {
        1 => a + b, 2 => a * b, 3 => T.Max(a, b), 4 => T.Min(a, b), _ => b,
    };

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ScatterNd<T>(RunParameters p) where T : unmanaged, INumber<T>
    {
        var yd = OpHelpers.Dims(_x, p);
        var ys = OpHelpers.Strides(yd);
        T* y = (T*)_y.P;
        T* u = (T*)_upd.P;
        var id = OpHelpers.Dims(_idx, p);
        int q = (int)id[^1];
        long tuples = OpHelpers.Prod(id, 0, id.Length - 1);
        long slice = OpHelpers.Prod(yd, q, yd.Length);
        for (long t = 0; t < tuples; t++)
        {
            long off = 0;
            for (int j = 0; j < q; j++)
            {
                off += OpHelpers.Wrap(OpHelpers.Idx(_idx, t * q + j), yd[j], "ScatterND") * ys[j];
            }

            for (long i = 0; i < slice; i++)
            {
                y[off + i] = Red(_red, y[off + i], u[t * slice + i]);
            }
        }
    }

    private void CopyChunk(int c)
    {
        long b0 = c * _copyPer;
        long b1 = Math.Min(_copyBytes, b0 + _copyPer);
        if (b1 > b0)
        {
            Buffer.MemoryCopy(_x.P + b0, _y.P + b0, b1 - b0, b1 - b0);
        }
    }

    private void RunElements(RunParameters p)
    {
        _yd = OpHelpers.Dims(_x, p);
        _ys = OpHelpers.Strides(_yd);
        _id = OpHelpers.Dims(_idx, p);
        int r = _id.Length;
        _outer = OpHelpers.Prod(_id, 0, _axis);
        _along = _id[_axis];
        _inner = OpHelpers.Prod(_id, _axis + 1, r);
        if (_outer * _along * _inner == 0)
        {
            return;
        }

        // The index tensor's trailing dimensions equal the data's: the inner coordinates map to contiguous output elements.
        _innerDense = true;
        for (int d = _axis + 1; d < r; d++)
        {
            _innerDense &= _id[d] == _yd[d];
        }

        // Split the inner coordinates only as far as needed to give every thread work.
        long work = _outer * _along * _inner;
        int chunks = CpuParallel.Chunks(work, MinScatterChunk);
        _innerChunks = (int)Math.Clamp((chunks + _outer - 1) / _outer, 1, Math.Max(1, _inner / 64));
        _innerPer = (_inner + _innerChunks - 1) / _innerChunks;
        CpuParallel.For((int)Math.Min(int.MaxValue, _outer * _innerChunks), _elementsBody);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ElementsChunk(int task)
    {
        if (_x.Type == DataType.F32)
        {
            Elements<float>(task);
        }
        else if (_x.Type == DataType.I32)
        {
            Elements<int>(task);
        }
        else
        {
            Elements<long>(task);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Elements<T>(int task) where T : unmanaged, INumber<T>
    {
        long o = task / _innerChunks;
        long i0 = task % _innerChunks * _innerPer;
        long i1 = Math.Min(_inner, i0 + _innerPer);
        if (i0 >= i1)
        {
            return;
        }

        // Output offset of the outer coordinates (index dimensions before the axis).
        long outerOff = 0;
        long rem = o;
        for (int d = _axis - 1; d >= 0; d--)
        {
            outerOff += rem % _id[d] * _ys[d];
            rem /= _id[d];
        }

        T* y = (T*)_y.P;
        T* u = (T*)_upd.P;
        long n = _yd[_axis];
        long stride = _ys[_axis];
        bool i64 = _idx.Type == DataType.I64;
        for (long a = 0; a < _along; a++)
        {
            long l0 = (o * _along + a) * _inner;
            for (long i = i0; i < i1; i++)
            {
                long l = l0 + i;
                long ix = i64 ? ((long*)_idx.P)[l] : ((int*)_idx.P)[l];
                if ((ulong)ix >= (ulong)n)
                {
                    ix = OpHelpers.Wrap(ix, n, "ScatterElements");
                }

                long off = outerOff + ix * stride + (_innerDense ? i : InnerOffset(i));
                y[off] = _red == 0 ? u[l] : Red(_red, y[off], u[l]);
            }
        }
    }

    /// <summary>Output offset of inner coordinate <paramref name="i"/> when the index tensor is smaller than the data after the axis.</summary>
    private long InnerOffset(long i)
    {
        long off = 0;
        for (int d = _id.Length - 1; d > _axis; d--)
        {
            off += i % _id[d] * _ys[d];
            i /= _id[d];
        }

        return off;
    }
}
