using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// A dynamically quantized product (#1714, ONNX <c>quantize_dynamic</c> files): <c>MatMul(clip(round(x / s) + z, 0, 255) - z', W)</c> for
/// f32 rows x, runtime one-element s, z (an integer) and z', and a weight of int8 codes W [N, K] (stored as <see cref="WeightFormat.Q8_0"/>
/// blocks with scale 1), followed by the per-column scale and bias of the file (<c>Mul</c> by a [N] or one-element vector, <c>Add</c>).
/// The rows are quantized while their <see cref="IntGemm"/> tiles are packed (<see cref="IntGemm.PackDynamic"/>: codes u - 128) and
/// multiplied on the integer tile, which sums each <see cref="IntGemm.KC"/> chunk in int32 and converts once (<see cref="IntGemm.Panels.WholeChunk"/>,
/// #1802: weight block scales and activation scale are all 1); the zero points go into one column term: Σ (u - z') · w = Σ (u - 128) · w + (128 - z') · Σ w.
/// The stored tile is ((sum + (128 - z') · Σ w) · scale + bias) · post-scale (DINOv2's layer scale), then <see cref="OutputEpilogue"/>
/// (bias, residual, activation).
/// </summary>
/// <remarks>
/// Same values as the decomposed graph (the codes are bit-equal and the products exact integers; sums are exact while they stay
/// below 2^24, as in the f32 GEMM of the integers it replaces). Static int8 QDQ products (#1794: <c>MatMul(clip(round(x / s), -128, 127), W)</c>,
/// no zero point, <c>fixedShift</c> 128) run the same way, optionally requantizing the scaled product in the store (the file's output
/// QuantizeLinear → DequantizeLinear, <c>clip(round(v / q), lo, hi) · q</c>) before the bias. On tiers without <see cref="IntGemm.ExactProducts"/>
/// (<c>pmaddubsw</c>, the x86 <c>sdot</c> emulation) the code -128 is packed as -127 and each such code's -1 · w is subtracted from the
/// sums afterwards (rows with one are scanned again), which keeps the sums exact on every integer tile. On Macs with SME a share of the
/// columns runs on Accelerate from f32 copies of the same codes (<c>DynamicInt8MatMulOp.Accelerate.cs</c>, #1812), with the same sums, or on
/// the native SME int8 kernel where its library is available (<c>DynamicInt8MatMulOp.Native.cs</c>, #1803). On Xeons with AMX
/// (#2036) the native AMX int8 kernel takes all columns on every core (same file).
/// </remarks>
internal sealed unsafe partial class DynamicInt8MatMulOp : CpuOp
{
    private const int GemmMinTilesPerBlock = 4;

    /// <summary>
    /// <c>SHARPLIGHT_CPU_INT8_WHOLE_CHUNK=0</c> converts and scales the tile's int32 sums every 32 values (the generic Q8_0 form) instead of
    /// once per <see cref="IntGemm.KC"/> chunk (#1802; A/B).
    /// </summary>
    private static readonly bool s_wholeChunk = FeatureToggles.ReadBool("SHARPLIGHT_CPU_INT8_WHOLE_CHUNK") is not false;

    private readonly TRef _x;
    private readonly TRef _scale;
    private readonly TRef? _zeroPoint;
    private readonly float _fixedShift;
    private readonly ColumnSource[] _requantScales;
    private readonly float _requantLo;
    private readonly float _requantHi;
    private readonly float* _columnRequant;
    private readonly bool _correctLow;
    private readonly sbyte* _codesT;
    private readonly int* _lowCounts;
    private readonly float _zeroPointOffset;
    private readonly TRef? _shift;
    private readonly byte* _w;
    private readonly float* _columnSums;
    private readonly ColumnSource[] _scales;
    private readonly ColumnSource[] _biases;
    private readonly ColumnSource[] _postScales;
    private readonly TRef _y;
    private readonly OutputEpilogue? _epilogue;
    private readonly long _n;
    private readonly long _k;
    private readonly long _rowBytes;
    private readonly int _group;
    private readonly int _aGroup;
    private readonly IntGemmChunkLayout _layout;
    private readonly float** _xrows;
    private readonly float* _offsets;
    private readonly float* _columnScale;
    private readonly float* _columnBias;
    private readonly float* _columnPostScale;
    private readonly Action<int> _packBody;
    private readonly Action<int> _gemmBody;
    private long _m;
    private float _s;
    private float _z;
    private int _mTiles;
    private long _aTileBytes;
    private byte* _aTiles;
    private int _panels;
    private int _tilesPerBlock;

    /// <summary>A run-time vector over a range of output columns: <see cref="Length"/> values, or one value for all of them.</summary>
    internal readonly record struct ColumnSource(TRef Values, long Start, long Length, bool Broadcast);

    /// <param name="x">f32 activation rows [M, K] (the input of the quantization).</param>
    /// <param name="scale">One-element quantization scale s.</param>
    /// <param name="zeroPoint">One-element zero point z added before the clip (plus <paramref name="zeroPointOffset"/>), or null for 0.</param>
    /// <param name="shift">One-element zero point z' subtracted from the codes, or null for <paramref name="fixedShift"/>.</param>
    /// <param name="codes">The weight's int8 codes, row-major [N, K].</param>
    /// <param name="n">Output columns N.</param>
    /// <param name="k">Values per row K (a multiple of 32).</param>
    /// <param name="y">Output rows [M, N].</param>
    /// <param name="scales">Column scales (none: 1).</param>
    /// <param name="biases">Column biases added after the scale (none: 0).</param>
    /// <param name="postScales">Column scales applied after the bias (none: 1).</param>
    /// <param name="epilogue">Further elementwise ops of the output, or null.</param>
    /// <param name="zeroPointOffset">Added to the zero point's value: 128 for the int8 codes of the graph's rewritten form
    /// (<c>Clip(Add(Round(·), z - 128), -128, 127)</c>, Core <c>QuantizedProducts</c>, #1716), whose zero-point input is z - 128, and for
    /// static codes <c>Clip(Round(·), -128, 127)</c> (no zero point).</param>
    /// <param name="fixedShift">z' when <paramref name="shift"/> is null: 128 for static codes (no correction term).</param>
    /// <param name="requantScales">Column scales q of a requantization <c>clip(round(v / q), lo, hi) · q</c> of the scaled product before the
    /// bias (none: no requantization).</param>
    /// <param name="requantLo">Lower clip bound of the requantization.</param>
    /// <param name="requantHi">Upper clip bound of the requantization.</param>
    public DynamicInt8MatMulOp(TRef x, TRef scale, TRef? zeroPoint, TRef? shift, ReadOnlySpan<sbyte> codes, long n, long k, TRef y,
        ColumnSource[] scales, ColumnSource[] biases, ColumnSource[] postScales, OutputEpilogue? epilogue, float zeroPointOffset = 0,
        float fixedShift = 0, ColumnSource[]? requantScales = null, float requantLo = -128f, float requantHi = 127f)
    {
        if (k % IntDot.BlockSize != 0 || codes.Length != n * k)
        {
            throw new ArgumentException($"Dynamic int8 product: K={k} is not a multiple of {IntDot.BlockSize} or the codes are not [{n}, {k}].");
        }

        _x = x;
        _scale = scale;
        _zeroPoint = zeroPoint;
        _zeroPointOffset = zeroPointOffset;
        _fixedShift = fixedShift;
        _shift = shift;
        _requantScales = requantScales ?? [];
        _requantLo = requantLo;
        _requantHi = requantHi;
        _y = y;
        _n = n;
        _k = k;
        _scales = scales;
        _biases = biases;
        _postScales = postScales;
        _epilogue = epilogue;
        _group = IntGemm.GroupOf(WeightFormat.Q8_0);
        _layout = IntGemm.LayoutOf(WeightFormat.Q8_0, _group, IntGemm.NeedsSigns(false));
        _aGroup = s_wholeChunk ? IntGemm.KC : _group;
        _rowBytes = k / Quant.BlockSize(WeightFormat.Q8_0) * Quant.BlockBytes(WeightFormat.Q8_0);
        _w = Mem.Alloc(n * _rowBytes, false);
        _columnSums = (float*)Mem.Alloc(n * sizeof(float), false);
        Encode(codes, n, k, _w, _rowBytes, _columnSums);
        _offsets = (float*)Mem.Alloc(n * sizeof(float), false);
        _columnScale = (float*)Mem.Alloc(n * sizeof(float), false);
        _columnBias = (float*)Mem.Alloc(n * sizeof(float), false);
        _columnPostScale = (float*)Mem.Alloc(n * sizeof(float), false);
        _columnRequant = (float*)Mem.Alloc(n * sizeof(float), false);
        long maxRows = Math.Max(1, x.MaxElements / Math.Max(1, k));
        _xrows = (float**)Mem.Alloc(maxRows * sizeof(float*), false);
        _correctLow = !IntGemm.ExactProducts;
        if (_correctLow)
        {
            // The weight codes by K (for subtracting a row of them per low activation code) and a low-code count per activation row.
            _codesT = (sbyte*)Mem.Alloc(n * k, false);
            for (long r = 0; r < n; r++)
            {
                for (long c = 0; c < k; c++)
                {
                    _codesT[c * n + r] = codes[(int)(r * k + c)];
                }
            }

            _lowCounts = (int*)Mem.Alloc(((maxRows + IntGemm.MR - 1) / IntGemm.MR * IntGemm.MR) * sizeof(int), false);
        }
        _packBody = PackBody;
        _gemmBody = GemmBody;
        _shareBody = ShareBody;
        _shareFinishBody = ShareFinishBody;
        _decodeShareBody = DecodeShareBody;
        _accelerate = AppleBlas.Enabled && MatMulOp.AccelerateAllowed && !_correctLow && n <= int.MaxValue && k <= int.MaxValue;
        _native = NativeInt8.Available && !_correctLow && n <= int.MaxValue && k <= NativeInt8.MaxK;
    }

    /// <inheritdoc/>
    public override string Name => (_zeroPoint is null ? "MatMul.StaticInt8 " : "MatMul.DynamicInt8 ") + $"{_n}x{_k}" + (_scales.Length > 0 ? "+Scale" : "")
        + (_requantScales.Length > 0 ? "+QDQ" : "") + (_biases.Length > 0 ? "+Bias" : "") + (_postScales.Length > 0 ? "+Scale" : "") + _epilogue?.Label;

    /// <inheritdoc/>
    public override void Dispose()
    {
        Mem.Free(_w);
        Mem.Free((byte*)_columnSums);
        Mem.Free((byte*)_offsets);
        Mem.Free((byte*)_columnScale);
        Mem.Free((byte*)_columnBias);
        Mem.Free((byte*)_columnPostScale);
        Mem.Free((byte*)_columnRequant);
        Mem.Free((byte*)_xrows);
        FreeShareCopy();
        FreeNativeCopy();
        if (_correctLow)
        {
            Mem.Free((byte*)_codesT);
            Mem.Free((byte*)_lowCounts);
        }
    }

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public override void Run(RunParameters p)
    {
        _m = _x.Rows(p);
        if (_m == 0)
        {
            return;
        }

        for (long r = 0; r < _m; r++)
        {
            _xrows[r] = _x.F(r);
        }

        _s = *(float*)_scale.P;
        _z = (_zeroPoint is null ? 0f : *(float*)_zeroPoint.P) + _zeroPointOffset;
        float shift = 128f - (_shift is null ? _fixedShift : *(float*)_shift.P);
        for (long j = 0; j < _n; j++)
        {
            _offsets[j] = shift * _columnSums[j];
            _columnScale[j] = 1f;
            _columnBias[j] = 0f;
            _columnPostScale[j] = 1f;
            _columnRequant[j] = 1f;
        }

        Fill(_requantScales, _columnRequant);
        Fill(_scales, _columnScale);
        Fill(_biases, _columnBias);
        Fill(_postScales, _columnPostScale);

        _mTiles = (int)((_m + IntGemm.MR - 1) / IntGemm.MR);
        _aTileBytes = IntGemm.ATileBytes(_k, _aGroup);
        _aTiles = ThreadScratch.Get(ThreadScratch.Caller, _mTiles * _aTileBytes);
        PlanShare();
        CpuParallel.For(_mTiles, _packBody);
        _panels = (int)((_n - _shareCols + IntGemm.NR - 1) / IntGemm.NR);
        int threads = CpuParallel.Threads;
        int blocks = 1;
        while ((long)_panels * blocks < 2L * threads && _mTiles / (blocks * 2) >= GemmMinTilesPerBlock)
        {
            blocks *= 2;
        }

        _tilesPerBlock = (_mTiles + blocks - 1) / blocks;
        if (_shareCols == 0)
        {
            CpuParallel.For(_panels * blocks, _gemmBody);
            return;
        }

        RunShare(_panels * blocks);
    }

    /// <summary>Copies the column sources' run-time values into <paramref name="dst"/> [N].</summary>
    private static void Fill(ColumnSource[] sources, float* dst)
    {
        foreach (var source in sources)
        {
            float* v = (float*)source.Values.P;
            for (long j = 0; j < source.Length; j++)
            {
                dst[source.Start + j] = source.Broadcast ? v[0] : v[j];
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void PackBody(int tile)
    {
        long r0 = (long)tile * IntGemm.MR;
        int rows = (int)Math.Min(IntGemm.MR, _m - r0);
        byte* scratch = ThreadScratch.Get(ThreadScratch.Worker, IntGemm.PackDynamicScratchBytes(_k));
        IntGemm.PackDynamic(_xrows + r0, rows, _k, _aGroup, _s, _z, _aTiles + tile * _aTileBytes, scratch, _correctLow ? _lowCounts + r0 : null,
            _shareCols > 0 && _nativeA == null ? _codesF32 + r0 * _k : null, _k, _nativeA, r0);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void GemmBody(int task)
    {
        int mr = IntGemm.MR;
        int nr = IntGemm.NR;
        int panel = task % _panels + _panel0;
        int block = task / _panels;
        int t0 = block * _tilesPerBlock;
        int t1 = Math.Min(_mTiles, t0 + _tilesPerBlock);
        if (t0 >= t1)
        {
            return;
        }

        long n0 = (long)panel * nr;
        int cols = (int)Math.Min(nr, _n - n0);
        bool signs = IntGemm.NeedsSigns(false);
        long chunkBytes = (IntGemm.BChunkBytes(IntGemm.KC, _group, signs) + 63) & ~63L;
        byte* chunk = ThreadScratch.Get(ThreadScratch.Worker, chunkBytes + IntGemm.PackBScratchBytes(IntGemm.KC));
        byte* decode = chunk + chunkBytes;
        float* y = (float*)_y.P;
        for (long kb = 0; kb < _k; kb += IntGemm.KC)
        {
            int kc = (int)Math.Min(IntGemm.KC, _k - kb);
            IntGemm.PackB(WeightFormat.Q8_0, _w + n0 * _rowBytes, _rowBytes, cols, kb, kc, _group, signs, chunk, decode);
            bool accumulate = kb > 0;
            bool last = kb + kc >= _k;
            for (int t = t0; t < t1; t++)
            {
                // Every weight block has scale 1 and the activation scale is 1: the whole chunk sums in int32 (#1802).
                var p = s_wholeChunk
                    ? IntGemm.Panels.WholeChunk(_aTiles + t * _aTileBytes, _k, kb, chunk, kc, _group, signs, _layout)
                    : new IntGemm.Panels(_aTiles + t * _aTileBytes, _k, kb, chunk, kc, _group, signs, _layout);
                float* c = y + (long)t * mr * _n + n0;
                int rows = (int)Math.Min(mr, _m - (long)t * mr);
                if (rows == mr && cols == nr)
                {
                    IntGemm.Tile(p, c, _n, accumulate);
                }
                else
                {
                    IntGemm.TileEdge(p, c, _n, accumulate, rows, cols);
                }

                if (last)
                {
                    if (_correctLow)
                    {
                        CorrectLowCodes(c, (long)t * mr, rows, n0, cols);
                    }

                    Finish(c, rows, n0, cols);
                    _epilogue?.ApplyTile(c, _n, (long)t * mr * _n + n0, rows, cols);
                }
            }
        }
    }

    /// <summary>
    /// Subtracts the weight codes of every activation code -128 that was packed as -127 (<see cref="IntGemm.PackDynamic"/>) from the
    /// tile's sums: rows that had one are scanned again for them.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void CorrectLowCodes(float* c, long r0, int rows, long n0, int cols)
    {
        for (int r = 0; r < rows; r++)
        {
            if (_lowCounts[r0 + r] == 0)
            {
                continue;
            }

            float* x = _xrows[r0 + r];
            float* row = c + r * _n;
            for (long kk = 0; kk < _k; kk++)
            {
                if (!IntGemm.IsLowCode(x[kk], _s, _z))
                {
                    continue;
                }

                sbyte* w = _codesT + kk * _n + n0;
                for (int j = 0; j < cols; j++)
                {
                    row[j] -= w[j];
                }
            }
        }
    }

    /// <summary>
    /// ((sum + offset) · scale [requantized] + bias) · post-scale over a stored tile (separate multiplies and adds, as the decomposed graph
    /// rounds; the requantization divides, rounds half to even and clips like its Div, Round and Clip).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Finish(float* c, int rows, long n0, int cols)
    {
        float* o = _offsets + n0;
        float* s = _columnScale + n0;
        float* b = _columnBias + n0;
        float* l = _columnPostScale + n0;
        float* q = _columnRequant + n0;
        bool requant = _requantScales.Length > 0;
        float lo = _requantLo;
        float hi = _requantHi;
        for (int r = 0; r < rows; r++)
        {
            float* row = c + r * _n;
            int j = 0;
            if (Vector256.IsHardwareAccelerated)
            {
                var vlo = Vector256.Create(lo);
                var vhi = Vector256.Create(hi);
                for (; j + 8 <= cols; j += 8)
                {
                    var v = (Vector256.Load(row + j) + Vector256.Load(o + j)) * Vector256.Load(s + j);
                    if (requant)
                    {
                        var vq = Vector256.Load(q + j);
                        v = Vector256.Min(Vector256.Max(Vector256.Round(v / vq), vlo), vhi) * vq;
                    }

                    ((v + Vector256.Load(b + j)) * Vector256.Load(l + j)).Store(row + j);
                }
            }
            else if (Vector128.IsHardwareAccelerated)
            {
                var vlo = Vector128.Create(lo);
                var vhi = Vector128.Create(hi);
                for (; j + 4 <= cols; j += 4)
                {
                    var v = (Vector128.Load(row + j) + Vector128.Load(o + j)) * Vector128.Load(s + j);
                    if (requant)
                    {
                        var vq = Vector128.Load(q + j);
                        v = Vector128.Min(Vector128.Max(Vector128.Round(v / vq), vlo), vhi) * vq;
                    }

                    ((v + Vector128.Load(b + j)) * Vector128.Load(l + j)).Store(row + j);
                }
            }

            for (; j < cols; j++)
            {
                float v = (row[j] + o[j]) * s[j];
                if (requant)
                {
                    v = Math.Min(Math.Max(MathF.Round(v / q[j], MidpointRounding.ToEven), lo), hi) * q[j];
                }

                row[j] = (v + b[j]) * l[j];
            }
        }
    }

    /// <summary>Q8_0 blocks ({ f16 d = 1; i8 q[32] }) of the codes and their sum per row.</summary>
    private static void Encode(ReadOnlySpan<sbyte> codes, long n, long k, byte* dst, long rowBytes, float* sums)
    {
        int blockSize = Quant.BlockSize(WeightFormat.Q8_0);
        int blockBytes = Quant.BlockBytes(WeightFormat.Q8_0);
        ushort one = BitConverter.HalfToUInt16Bits((Half)1f);
        for (long r = 0; r < n; r++)
        {
            long sum = 0;
            for (long b = 0; b < k / blockSize; b++)
            {
                byte* block = dst + r * rowBytes + b * blockBytes;
                *(ushort*)block = one;
                for (int i = 0; i < blockSize; i++)
                {
                    sbyte c = codes[(int)(r * k + b * blockSize + i)];
                    block[2 + i] = (byte)c;
                    sum += c;
                }
            }

            sums[r] = sum;
        }
    }
}
