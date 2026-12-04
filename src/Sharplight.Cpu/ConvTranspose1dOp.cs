using System.Runtime.CompilerServices;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// 1-D transposed convolution of a dense f32 time-major signal <c>[T, C]</c> with a weight <c>[C, O/groups, K]</c> (see <c>StandardOps.ConvTranspose1d</c>).
/// Ungrouped, it is a GEMM followed by an overlap-add (#1433): the weight is already the row-major matrix <c>[C, O·K]</c>, so blocks of input rows are multiplied by it in
/// place (<see cref="Gemm.Tile"/>, parallel over row panels × column chunks) into a scratch <c>Z [rows, O·K]</c>, and every <c>Z[t, o·K + k]</c> is added to output row
/// <c>t·stride + k − crop_left</c> (parallel over output channels, so no two threads write one value). Grouped, a gather per output position (parallel over output positions).
/// </summary>
internal sealed unsafe class ConvTranspose1dOp : CpuOp
{
    // Floats of one block of input rows' GEMM output (4 MB at most).
    private const long BlockFloats = 1L << 20;

    private readonly TRef _x;
    private readonly TRef _w;
    private readonly TRef? _bias;
    private readonly TRef _y;
    private readonly int _stride;
    private readonly int _cropLeft;
    private readonly int _groups;
    private readonly Action<int> _body;
    private readonly Action<int> _fillBody;
    private readonly Action<int> _gemmBody;
    private readonly Action<int> _addBody;
    private long _tin;
    private long _tout;
    private long _per;

    // The GEMM path's block state (the scratch pointers are valid during a run).
    private float* _apack;
    private float* _z;
    private long _blockRows;
    private long _t0;
    private long _rows;
    private int _panels;
    private int _colTiles;
    private int _tilesPerTask;
    private int _colTasks;

    /// <summary>Creates the op.</summary>
    public ConvTranspose1dOp(TRef x, TRef w, TRef? bias, TRef y, int stride, int cropLeft, int groups)
    {
        _x = x;
        _w = w;
        _bias = bias;
        _y = y;
        _stride = stride;
        _cropLeft = cropLeft;
        _groups = groups;
        _body = Body;
        _fillBody = FillBody;
        _gemmBody = GemmBody;
        _addBody = AddBody;
    }

    public override string Name => "ConvTranspose1d";

    public override void Run(RunParameters p)
    {
        _tin = _x.Dim(0, p);
        _tout = _y.Dim(0, p);
        if (_tout == 0)
        {
            return;
        }

        if (_groups == 1 && _tin > 0)
        {
            RunGemm();
            return;
        }

        long work = _w.Dims[0] * _w.Dims[1] * _w.Dims[2] / _stride;
        var (chunks, per) = OpHelpers.Split(_tout, work);
        _per = per;
        CpuParallel.For(chunks, _body);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RunGemm()
    {
        int mr = Gemm.MR;
        int nr = Gemm.NR;
        long channels = _w.Dims[0];
        long n = _w.Dims[1] * _w.Dims[2];
        long outputs = _w.Dims[1];
        // Rows per block: a multiple of the panel height whose GEMM output fits the scratch budget, no more than the input has. The packed rows and the GEMM output share
        // the calling thread's scratch.
        _blockRows = Math.Min(Math.Max(mr, BlockFloats / n / mr * mr), (_tin + mr - 1) / mr * mr);
        _apack = (float*)ThreadScratch.Get(ThreadScratch.Caller, _blockRows * (channels + n) * 4);
        _z = _apack + (_blockRows * channels);

        // The output starts as the bias (or zeros); the blocks add their contributions to it.
        int fills = (int)Math.Max(1, Math.Min(_tout, CpuParallel.Chunks(_tout * outputs, 16384)));
        _per = (_tout + fills - 1) / fills;
        CpuParallel.For(fills, _fillBody);

        _colTiles = (int)((n + nr - 1) / nr);
        for (_t0 = 0; _t0 < _tin; _t0 += _blockRows)
        {
            _rows = Math.Min(_blockRows, _tin - _t0);
            _panels = (int)((_rows + mr - 1) / mr);
            float* x = (float*)_x.P + (_t0 * channels);
            for (int panel = 0; panel < _panels; panel++)
            {
                int rows = (int)Math.Min(mr, _rows - ((long)panel * mr));
                Gemm.PackA(_apack + ((long)panel * channels * mr), x + ((long)panel * mr * channels), channels, 1, rows, (int)channels, 1f);
            }

            // Enough tasks to keep every thread busy, each a run of column tiles of one row panel (one weight stripe read per panel).
            long target = 4L * CpuParallel.Threads;
            _tilesPerTask = (int)Math.Max(1, Math.Min(_colTiles, (_colTiles * (long)_panels) / target));
            _colTasks = (_colTiles + _tilesPerTask - 1) / _tilesPerTask;
            CpuParallel.For(_panels * _colTasks, _gemmBody);

            int adds = (int)Math.Max(1, Math.Min(outputs, CpuParallel.Chunks(_rows * n, 16384)));
            _per = (outputs + adds - 1) / adds;
            CpuParallel.For(adds, _addBody);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void FillBody(int chunk)
    {
        long first = chunk * _per;
        long last = Math.Min(_tout, first + _per);
        long outputs = _w.Dims[1];
        float* y = (float*)_y.P;
        float* bias = _bias is null ? null : (float*)_bias.P;
        for (long u = first; u < last; u++)
        {
            var row = new Span<float>(y + (u * outputs), (int)outputs);
            if (bias is null)
            {
                row.Clear();
            }
            else
            {
                new ReadOnlySpan<float>(bias, (int)outputs).CopyTo(row);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void GemmBody(int task)
    {
        int mr = Gemm.MR;
        int nr = Gemm.NR;
        int kcMax = Gemm.KC;
        int panel = task / _colTasks;
        int firstTile = task % _colTasks * _tilesPerTask;
        int lastTile = Math.Min(_colTiles, firstTile + _tilesPerTask);
        long channels = _w.Dims[0];
        long n = _w.Dims[1] * _w.Dims[2];
        int rows = (int)Math.Min(mr, _rows - ((long)panel * mr));
        float* a = _apack + ((long)panel * channels * mr);
        float* w = (float*)_w.P;
        float* z = _z + ((long)panel * mr * n);
        for (long kb = 0; kb < channels; kb += kcMax)
        {
            int kc = (int)Math.Min(kcMax, channels - kb);
            for (int tile = firstTile; tile < lastTile; tile++)
            {
                long n0 = (long)tile * nr;
                int cols = (int)Math.Min(nr, n - n0);
                if (rows == mr && cols == nr)
                {
                    Gemm.Tile(a + (kb * mr), w + (kb * n) + n0, n, z + n0, n, kc, null, kb > 0);
                }
                else
                {
                    Gemm.TileEdge(a + (kb * mr), w + (kb * n) + n0, n, z + n0, n, kc, null, kb > 0, rows, cols);
                }
            }
        }
    }

    // Overlap-add of the block's Z rows into the output rows, for a range of output channels.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void AddBody(int chunk)
    {
        long outputs = _w.Dims[1];
        long taps = _w.Dims[2];
        long n = outputs * taps;
        long first = chunk * _per;
        long last = Math.Min(outputs, first + _per);
        float* y = (float*)_y.P;
        for (long t = 0; t < _rows; t++)
        {
            float* zr = _z + (t * n);
            long u0 = ((_t0 + t) * _stride) - _cropLeft;
            for (long k = 0; k < taps; k++)
            {
                long u = u0 + k;
                if (u < 0 || u >= _tout)
                {
                    continue;
                }

                float* yr = y + (u * outputs);
                for (long o = first; o < last; o++)
                {
                    yr[o] += zr[(o * taps) + k];
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Body(int chunk)
    {
        long first = chunk * _per;
        long last = Math.Min(_tout, first + _per);
        long channels = _x.Dims[0 + 1];
        long perGroup = channels / _groups;
        long outPerGroup = _w.Dims[1];
        long outputs = outPerGroup * _groups;
        long taps = _w.Dims[2];
        float* x = (float*)_x.P;
        float* w = (float*)_w.P;
        float* bias = _bias is null ? null : (float*)_bias.P;
        float* y = (float*)_y.P;
        for (long u = first; u < last; u++)
        {
            for (long o = 0; o < outputs; o++)
            {
                long group = o / outPerGroup;
                long oi = o % outPerGroup;
                float acc = bias is null ? 0f : bias[o];
                for (long k = 0; k < taps; k++)
                {
                    long num = u + _cropLeft - k;
                    if (num < 0 || num % _stride != 0)
                    {
                        continue;
                    }

                    long t = num / _stride;
                    if (t >= _tin)
                    {
                        continue;
                    }

                    float* xr = x + (t * channels) + (group * perGroup);
                    float* wk = w + (group * perGroup * outPerGroup * taps) + (oi * taps) + k;
                    for (long c = 0; c < perGroup; c++)
                    {
                        acc += xr[c] * wk[c * outPerGroup * taps];
                    }
                }

                y[(u * outputs) + o] = acc;
            }
        }
    }
}
