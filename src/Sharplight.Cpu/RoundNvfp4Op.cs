using System.Runtime.CompilerServices;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>NVFP4 fake quantization of every row of the last axis (<c>RoundNvfp4</c>), rows in parallel; see <see cref="Nvfp4"/>.</summary>
internal sealed unsafe class RoundNvfp4Op : CpuOp
{
    private readonly TRef _x;
    private readonly TRef _y;
    private readonly Action<int> _body;
    private long _rows;
    private long _cols;
    private long _per;

    public override string Name => "RoundNvfp4";

    public RoundNvfp4Op(TRef x, TRef y)
    {
        _x = x;
        _y = y;
        _body = Body;
    }

    public override void Run(RunParameters p)
    {
        _rows = _x.Rows(p);
        _cols = _x.Cols(p);
        if (_rows == 0 || _cols == 0)
        {
            return;
        }

        int chunks = (int)Math.Min(_rows, CpuParallel.Chunks(_rows * _cols, 16384));
        _per = (_rows + chunks - 1) / chunks;
        CpuParallel.For(chunks, _body);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Body(int c)
    {
        long s = c * _per;
        long e = Math.Min(_rows, s + _per);
        int n = (int)_cols;
        for (long r = s; r < e; r++)
        {
            Nvfp4.RoundGroups(new ReadOnlySpan<float>(_x.F(r), n), new Span<float>((float*)_y.P + r * n, n));
        }
    }
}
