using System.Runtime.CompilerServices;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// 1-D convolution of a dense f32 time-major signal <c>[T, C]</c> with a weight <c>[O, C/groups, K]</c> (see <c>StandardOps.Conv1d</c>);
/// zero padding handled by clipping the taps. Ungrouped with a static weight and at least <see cref="GemmMinOutputs"/> outputs, an im2col GEMM (#1433): blocks of output
/// positions are packed as rows of their taps' input rows (<see cref="Gemm.PackA"/> layout, zeros for padding) and multiplied by the weight repacked once as the row-major
/// matrix <c>[K·C, O]</c> (<see cref="Gemm.Tile"/>, parallel over row panels × column chunks); otherwise a gather per output position (parallel over output positions).
/// An <see cref="OutputEpilogue"/> (residual Add, activation; #1439) runs on each task's outputs while they are in cache: the SEANet residual blocks' Conv1d → Elu and
/// Conv1d → Add are one pass instead of three. The GEMM path also takes an input activation (#1439, the SEANet Elu before each convolution whose input has other readers):
/// before a block is packed, the input rows its taps read are activated once into a scratch the size of the block (cache resident), so the activation costs one evaluation
/// per input value and no round trip of a whole activated tensor through memory; padding stays zeros (the activated tensor's padding).
/// </summary>
internal sealed unsafe partial class Conv1dOp : CpuOp
{
    private readonly TRef _x;
    private readonly TRef _w;
    private readonly TRef? _bias;
    private readonly TRef _y;
    private readonly int _stride;
    private readonly int _padLeft;
    private readonly int _dilation;
    private readonly int _groups;
    private readonly bool _reflect;
    private readonly int _maxPad;
    private readonly OutputEpilogue? _epilogue;
    private readonly UnaryKind? _inputActivation;
    private readonly float _inputScale;
    private readonly float _inputBias;
    /// <summary>The fewest outputs of the GEMM path (fewer waste most of a tile's columns).</summary>
    private const long GemmMinOutputs = 8;

    // Floats of one block's packed rows (4 MB at most).
    private const long BlockFloats = 1L << 20;

    private readonly Action<int> _body;
    private readonly Action<int> _packBody;
    private readonly Action<int> _gemmBody;
    private readonly bool _gemm;
    private long _tin;
    private long _tout;
    private long _per;

    // The GEMM path: the repacked weight (of the weight pointer it was packed from) and the block state (the scratch pointer is valid during a run).
    private float* _wpack;
    private byte* _wpackSource;
    private float* _apack;
    private long _blockRows;
    private long _t0;
    private long _rows;
    private int _panels;
    private int _colTiles;
    private int _tilesPerTask;
    private int _colTasks;

    // The input activation: the activated rows [_actFirst, ...) of the current block (owned, grown on demand), the rows the pack reads (x or the activated rows' base).
    private readonly Action<int> _activateBody;
    private float* _act;
    private long _actFloats;
    private long _actFirst;
    private long _actCount;
    private long _actPer;
    private float* _src;

    /// <summary>Creates the op.</summary>
    /// <param name="x">The input <c>[T, C]</c>.</param>
    /// <param name="w">The weight <c>[O, C/groups, K]</c>.</param>
    /// <param name="bias">The bias <c>[O]</c>, or <see langword="null"/>.</param>
    /// <param name="y">The output <c>[T', O]</c>.</param>
    /// <param name="stride">The stride.</param>
    /// <param name="padLeft">The padding before the signal.</param>
    /// <param name="dilation">The dilation of the taps.</param>
    /// <param name="groups">The groups.</param>
    /// <param name="reflect">Reflect padding instead of zeros.</param>
    /// <param name="padRight">The padding after the signal.</param>
    /// <param name="weightIsStatic">The weight is a weight or constant (the same values in every run), so it can be repacked once.</param>
    /// <param name="epilogue">Elementwise ops applied to the outputs after the bias, or <see langword="null"/>.</param>
    /// <param name="inputActivation">A unary activation of <paramref name="x"/> the convolution reads instead of <paramref name="x"/> (only where
    /// <see cref="TakesInputActivation"/>), or <see langword="null"/>.</param>
    /// <param name="inputScale">The input activation's first parameter (as <see cref="UnaryOp"/>'s).</param>
    /// <param name="inputBias">The input activation's second parameter.</param>
    public Conv1dOp(TRef x, TRef w, TRef? bias, TRef y, int stride, int padLeft, int dilation, int groups, bool reflect = false, int padRight = 0, bool weightIsStatic = false,
        OutputEpilogue? epilogue = null, UnaryKind? inputActivation = null, float inputScale = 1, float inputBias = 0)
    {
        _epilogue = epilogue;
        _gemm = weightIsStatic && groups == 1 && w.Dims[0] >= GemmMinOutputs;
        if (inputActivation is not null && !TakesInputActivation(weightIsStatic, groups, w.Dims[0], reflect))
        {
            throw new ArgumentException("An input activation needs the GEMM path with zero padding.", nameof(inputActivation));
        }

        _inputActivation = inputActivation;
        _inputScale = inputScale;
        _inputBias = inputBias;
        _activateBody = ActivateBody;
        _packBody = PackBody;
        _gemmBody = GemmBody;
        _reflect = reflect;
        _maxPad = Math.Max(padLeft, padRight);
        _x = x;
        _w = w;
        _bias = bias;
        _y = y;
        _stride = stride;
        _padLeft = padLeft;
        _dilation = dilation;
        _groups = groups;
        _body = Body;
        _accelerate = _gemm && AppleBlas.Enabled && AccelerateAllowed && w.Dims[0] <= int.MaxValue && w.Dims[1] * w.Dims[2] <= int.MaxValue;
        if (_accelerate)
        {
            _product = new AppleBlasProduct();
            _gatherBody = GatherBody;
            _finishBody = FinishBody;
        }
    }

    public override string Name => "Conv1d" + (_inputActivation is { } a ? "(" + a + ")" : "") + _epilogue?.Label;

    /// <summary>
    /// Whether a convolution of <paramref name="outputs"/> outputs takes an input activation: the GEMM path (a static weight, ungrouped, at least
    /// <see cref="GemmMinOutputs"/> outputs) with zero padding.
    /// </summary>
    public static bool TakesInputActivation(bool weightIsStatic, long groups, long outputs, bool reflect)
        => weightIsStatic && groups == 1 && outputs >= GemmMinOutputs && !reflect;

    public override void Run(RunParameters p)
    {
        _tin = _x.Dim(0, p);
        _tout = _y.Dim(0, p);
        if (_tout == 0)
        {
            return;
        }

        if (_gemm)
        {
            RunGemm();
            return;
        }

        long work = _w.Dims[0] * _w.Dims[1] * _w.Dims[2];
        var (chunks, per) = OpHelpers.Split(_tout, work);
        _per = per;
        CpuParallel.For(chunks, _body);
    }

    public override void Dispose()
    {
        Mem.Free((byte*)_wpack);
        _wpack = null;
        Mem.Free((byte*)_act);
        _act = null;
        _actFloats = 0;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RunGemm()
    {
        int mr = Gemm.MR;
        int nr = Gemm.NR;
        long outputs = _w.Dims[0];
        long depth = _w.Dims[1] * _w.Dims[2];
        if (_wpack == null || _wpackSource != _w.P)
        {
            PackWeight();
        }

        if (AccelerateRun())
        {
            RunAccelerate();
            return;
        }

        // Rows per block: a multiple of the panel height whose packed rows fit the scratch budget, no more than the output has (the calling thread's scratch).
        _blockRows = Math.Min(Math.Max(mr, BlockFloats / depth / mr * mr), (_tout + mr - 1) / mr * mr);
        _apack = (float*)ThreadScratch.Get(ThreadScratch.Caller, _blockRows * depth * 4);

        _colTiles = (int)((outputs + nr - 1) / nr);
        for (_t0 = 0; _t0 < _tout; _t0 += _blockRows)
        {
            _rows = Math.Min(_blockRows, _tout - _t0);
            _panels = (int)((_rows + mr - 1) / mr);
            _src = (float*)_x.P;
            if (_inputActivation is not null)
            {
                ActivateBlock();
            }

            CpuParallel.For(_panels, _packBody);

            // Enough tasks to keep every thread busy, each a run of column tiles of one row panel.
            long target = 4L * CpuParallel.Threads;
            _tilesPerTask = (int)Math.Max(1, Math.Min(_colTiles, (_colTiles * (long)_panels) / target));
            _colTasks = (_colTiles + _tilesPerTask - 1) / _tilesPerTask;
            CpuParallel.For(_panels * _colTasks, _gemmBody);
        }
    }

    // Activates the input rows the block's taps read ([first, last] clipped to the signal) into _act and points _src at them.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ActivateBlock()
    {
        long channels = _w.Dims[1];
        long first = Math.Max(0, (_t0 * _stride) - _padLeft);
        long end = Math.Min(_tin, ((_t0 + _rows - 1) * _stride) - _padLeft + ((_w.Dims[2] - 1) * _dilation) + 1);
        if (end <= first)
        {
            return;
        }

        long floats = (end - first) * channels;
        if (floats > _actFloats)
        {
            Mem.Free((byte*)_act);
            _act = (float*)Mem.Alloc(floats * 4, false);
            _actFloats = floats;
        }

        _actFirst = first * channels;
        _actCount = floats;
        int chunks = CpuParallel.Chunks(floats, 32768);
        _actPer = (floats + chunks - 1) / chunks;
        CpuParallel.For(chunks, _activateBody);
        _src = _act - _actFirst;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ActivateBody(int chunk)
    {
        long s = chunk * _actPer;
        long e = Math.Min(_actCount, s + _actPer);
        if (s < e)
        {
            ScalarMath.Unary(_inputActivation!.Value, (float*)_x.P + _actFirst + s, _act + s, e - s, _inputScale, _inputBias);
        }
    }

    // wpack[(k·C + c)·O + o] = w[(o·C + c)·K + k].
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void PackWeight()
    {
        long outputs = _w.Dims[0];
        long channels = _w.Dims[1];
        long taps = _w.Dims[2];
        if (_wpack == null)
        {
            _wpack = (float*)Mem.Alloc(outputs * channels * taps * 4, false);
        }

        float* w = (float*)_w.P;
        for (long o = 0; o < outputs; o++)
        {
            for (long c = 0; c < channels; c++)
            {
                float* src = w + (((o * channels) + c) * taps);
                for (long k = 0; k < taps; k++)
                {
                    _wpack[((((k * channels) + c)) * outputs) + o] = src[k];
                }
            }
        }

        _wpackSource = _w.P;
    }

    // Packs the block's row panel: dst[(k·C + c)·MR + i] = x[source row of position t0 + panel·MR + i at tap k, c], zeros for padding and past the block's rows.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void PackBody(int panel)
    {
        int mr = Gemm.MR;
        long channels = _w.Dims[1];
        long taps = _w.Dims[2];
        long depth = channels * taps;
        float* x = _src;
        float* dst = _apack + (panel * depth * mr);
        long first = _t0 + ((long)panel * mr);
        int rows = (int)Math.Min(mr, _t0 + _rows - first);
        for (long k = 0; k < taps; k++)
        {
            float* d = dst + (k * channels * mr);
            for (int i = 0; i < mr; i++)
            {
                long ti = i < rows ? Source(first + i, k) : -1;
                if (ti < 0)
                {
                    for (long c = 0; c < channels; c++)
                    {
                        d[(c * mr) + i] = 0f;
                    }

                    continue;
                }

                float* xr = x + (ti * channels);
                for (long c = 0; c < channels; c++)
                {
                    d[(c * mr) + i] = xr[c];
                }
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
        long outputs = _w.Dims[0];
        long depth = _w.Dims[1] * _w.Dims[2];
        long row0 = _t0 + ((long)panel * mr);
        int rows = (int)Math.Min(mr, _t0 + _rows - row0);
        float* a = _apack + (panel * depth * mr);
        float* y = (float*)_y.P + (row0 * outputs);
        for (long kb = 0; kb < depth; kb += kcMax)
        {
            int kc = (int)Math.Min(kcMax, depth - kb);
            for (int tile = firstTile; tile < lastTile; tile++)
            {
                long n0 = (long)tile * nr;
                int cols = (int)Math.Min(nr, outputs - n0);
                if (rows == mr && cols == nr)
                {
                    Gemm.Tile(a + (kb * mr), _wpack + (kb * outputs) + n0, outputs, y + n0, outputs, kc, null, kb > 0);
                }
                else
                {
                    Gemm.TileEdge(a + (kb * mr), _wpack + (kb * outputs) + n0, outputs, y + n0, outputs, kc, null, kb > 0, rows, cols);
                }
            }
        }

        long c0 = (long)firstTile * nr;
        long c1 = Math.Min(outputs, (long)lastTile * nr);
        if (_bias is not null)
        {
            float* bias = (float*)_bias.P;
            for (int i = 0; i < rows; i++)
            {
                float* yr = y + (i * outputs);
                for (long o = c0; o < c1; o++)
                {
                    yr[o] += bias[o];
                }
            }
        }

        _epilogue?.ApplyTile(y + c0, outputs, (row0 * outputs) + c0, rows, (int)(c1 - c0));
    }

    // The input row of output position t at tap k, or -1 for a padding zero.
    private long Source(long t, long k)
    {
        long ti = (t * _stride) - _padLeft + (k * _dilation);
        if (_reflect)
        {
            ti = Reflect(ti, Math.Max(_tin, _maxPad + 1));
            return ti >= _tin ? -1 : ti;
        }

        return ti < 0 || ti >= _tin ? -1 : ti;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Body(int chunk)
    {
        long first = chunk * _per;
        long last = Math.Min(_tout, first + _per);
        long channels = _x.Dims[1];
        long outputs = _w.Dims[0];
        long perGroup = _w.Dims[1];
        long taps = _w.Dims[2];
        long outPerGroup = outputs / _groups;
        float* x = (float*)_x.P;
        float* w = (float*)_w.P;
        float* bias = _bias is null ? null : (float*)_bias.P;
        float* y = (float*)_y.P;
        for (long t = first; t < last; t++)
        {
            long origin = (t * _stride) - _padLeft;
            for (long o = 0; o < outputs; o++)
            {
                long group = o / outPerGroup;
                float acc = bias is null ? 0f : bias[o];
                float* wo = w + (o * perGroup * taps);
                for (long k = 0; k < taps; k++)
                {
                    long ti = origin + (k * _dilation);
                    if (_reflect)
                    {
                        ti = Reflect(ti, Math.Max(_tin, _maxPad + 1));
                        if (ti >= _tin)
                        {
                            continue;
                        }
                    }
                    else if (ti < 0 || ti >= _tin)
                    {
                        continue;
                    }

                    float* xr = x + (ti * channels) + (group * perGroup);
                    float* wk = wo + k;
                    for (long c = 0; c < perGroup; c++)
                    {
                        acc += xr[c] * wk[c * taps];
                    }
                }

                y[(t * outputs) + o] = acc;
            }

            _epilogue?.Apply(y + (t * outputs), t * outputs, outputs);
        }
    }

    // Reflects over the signal, or, when it is not longer than the padding, over the signal extended by zeros to padding + 1 samples
    // (transformers' _pad1d); the caller skips taps on those zeros.
    private static long Reflect(long index, long length)
    {
        if (index < 0)
        {
            return -index;
        }

        return index >= length ? (2 * (length - 1)) - index : index;
    }
}
