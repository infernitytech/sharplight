using System.Runtime.CompilerServices;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Cpu;

/// <summary>
/// <c>y[i, ...] = start + i · delta</c> over a dense output whose outer extent may be symbolic (ONNX Range / ConstantOfShape). Large
/// outputs are filled in parallel element ranges.
/// </summary>
internal sealed unsafe class FillOp : CpuOp
{
    private const long MinChunkElements = 1L << 16;
    private readonly TRef _y;
    private readonly double _start;
    private readonly double _delta;
    private readonly Action<int> _body;
    private long _inner;
    private long _total;
    private long _per;

    public FillOp(TRef y, double start, double delta)
    {
        _y = y;
        _start = start;
        _delta = delta;
        _body = Chunk;
    }

    public override string Name => "Fill";

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public override void Run(RunParameters p)
    {
        long rows = _y.Rank == 0 ? 1 : _y.Dim(0, p);
        _inner = _y.Rank == 0 ? 1 : _y.MaxElements / Math.Max(1, _y.Dims[0]);
        _total = rows * _inner;
        if (_total == 0)
        {
            return;
        }

        int chunks = CpuParallel.Chunks(_total, MinChunkElements);
        _per = ((_total + chunks - 1) / chunks + 63) & ~63L;
        CpuParallel.For((int)((_total + _per - 1) / _per), _body);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Chunk(int c)
    {
        long s = c * _per;
        long e = Math.Min(_total, s + _per);
        while (s < e)
        {
            long r = s / _inner;
            long end = Math.Min(e, (r + 1) * _inner);
            double v = _start + r * _delta;
            int count = (int)(end - s);
            if (_y.Type == DataType.I32)
            {
                new Span<int>((int*)_y.P + s, count).Fill((int)v);
            }
            else if (_y.Type == DataType.I64)
            {
                new Span<long>((long*)_y.P + s, count).Fill((long)v);
            }
            else
            {
                new Span<float>((float*)_y.P + s, count).Fill((float)v);
            }

            s = end;
        }
    }
}
