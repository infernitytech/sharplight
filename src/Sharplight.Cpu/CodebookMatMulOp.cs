using System.Numerics;
using System.Runtime.CompilerServices;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Cpu;

/// <summary>
/// Additive codebook (AQLM) matrix product (<see cref="Graph.StandardOps.CodebookMatMul"/>). Few activation rows are multiplied one by one
/// with four weight rows decoded in registers (<see cref="CodebookKernels"/>); more rows share blocks of four weight rows decoded into f32
/// scratch, and prompt-sized batches run the dense GEMM on panels decoded the same way. The output group's scale is applied to the dot product. The weights are never stored dense; codebooks of at
/// most <see cref="WidenedValues"/> values are kept widened to f32.
/// <para>
/// With several last-level caches (<see cref="DiagnosticSwitches.CodebookWarm"/>), decode-sized products first read the codebooks
/// sequentially, once per cache, its threads taking <see cref="WarmSliceBytes"/> slices by turns, and split their rows into one range per
/// cache: every CCD otherwise fetches each codebook vector by a random read from memory (#530, benchmarks §245).
/// </para>
/// </summary>
internal sealed unsafe class CodebookMatMulOp : CpuOp
{
    /// <summary>Weight rows decoded and multiplied together.</summary>
    private const int RowBlock = 4;

    /// <summary>
    /// Activation rows up to which every row is computed alone, as a single row is (the register kernels, or the one-row dots), so a
    /// speculative verification step (2-4 rows) gives the logits of plain one-row decoding bit for bit (<see cref="MatMulOp"/> does the same).
    /// </summary>
    private const int SingleRows = 4;

    /// <summary>Columns of four decoded weight rows that stay in the L1 cache.</summary>
    private const int ScratchColumns = 1024;

    /// <summary>Codebooks up to this many values are widened to f32 once (128 KiB at most, the L2 cache).</summary>
    private const long WidenedValues = 32768;

    /// <summary>Codebook bytes one thread reads per claim when it warms its last-level cache.</summary>
    private const long WarmSliceBytes = 65536;

    /// <summary>Longs between two caches' warm counters (128 bytes: adjacent-line prefetch pairs).</summary>
    private const int CounterStride = 16;

    /// <summary>
    /// Rows from which the weight is decoded panel by panel into the dense GEMM (<see cref="MatMulOp"/>) instead of row blocks for dots
    /// (<c>SHARPLIGHT_CPU_CODEBOOK_GEMM_MIN_ROWS</c>, 0: never; at least <see cref="MatMulOp.GemmMinRows"/>; #519, benchmarks §243.5). 24 on
    /// x86 vector tiers (even with the dots at 16-24 rows on AVX2 / AVX-512), never on the scalar tier, where it is slower; 128 on NEON (not
    /// measured: its tile is narrow and the panels are interleaved value by value, as they were where the crossover lay above 32 rows).
    /// </summary>
    private static readonly int s_gemmMinRows = (DiagnosticSwitches.CodebookGemmMinRows ?? (!CpuIsa.Use128 ? 0 : CpuIsa.UseNeon ? 128 : 24)) is > 0 and var rows
        ? Math.Max(rows, MatMulOp.GemmMinRows) : 0;

    private readonly TRef _x;
    private readonly TRef _codes;
    private readonly TRef _books;
    private readonly TRef _scales;
    private readonly TRef _y;
    private readonly long _n;
    private readonly long _k;
    private readonly long _outGroup;
    private readonly long _inGroup;
    private readonly long _inGroups;
    private readonly long _codebookCount;
    private readonly long _codebookSize;
    private readonly int _codeBytes;
    private readonly bool _bf16;
    private readonly Action<int> _body;
    private readonly DotKernel? _kernel;
    private readonly DecodeKernel? _decode;
    private readonly bool _widen;
    private readonly bool _scaleActivations;
    private float[]? _scaleValues;
    private float[]? _widenedBooks;
    private float* _widened;
    private readonly MatMulOp? _gemm;
    private bool _registers;
    private float* _scaled;
    private float[] _rowFactors = [];
    private long _m;
    private long _blocksPerTask;
    private long _blocks;
    private long _bookBytes;
    private bool _warm;
    private long[] _warmed = [];

    [ThreadStatic]
    private static float[]? t_rows;

    [ThreadStatic]
    private static float[]? t_scaled;

    /// <summary>Where <see cref="Warm"/> stores its sum, so the loads are not removed.</summary>
    [ThreadStatic]
    private static long t_warmSink;

    private delegate void DotKernel(float* x, in CodebookRows rows, float* res);

    private delegate void DecodeKernel(in CodebookRows rows, int row, nint first, nint groups, float* dst);

    public override string Name => "CodebookMatMul";

    public override string Detail => $"{_n}x{_k} {_codebookCount}x{_codebookSize} g{_outGroup}x{_inGroup}";

    public CodebookMatMulOp(TRef x, TRef codes, TRef books, TRef scales, TRef y)
    {
        _x = x;
        _codes = codes;
        _books = books;
        _scales = scales;
        _y = y;
        _codebookCount = books.Dims[0];
        _codebookSize = books.Dims[1];
        _outGroup = books.Dims[2];
        _inGroup = books.Dims[3];
        _inGroups = codes.Dims[1];
        _n = codes.Dims[0] * _outGroup;
        _k = _inGroups * _inGroup;
        _codeBytes = codes.Type.BlockBytes;
        _bf16 = books.Type == DataType.BF16;
        _widen = _codebookCount * _codebookSize * _outGroup * _inGroup <= WidenedValues;
        (_kernel, _decode) = SelectKernels();
        _scaleActivations = _kernel is not null && !_widen && !_bf16;
        _bookBytes = _codebookCount * _codebookSize * _outGroup * VectorBytes;
        _body = Body;
        if (s_gemmMinRows > 0 && Gemm.KC % _inGroup == 0)
        {
            // Only the shape of this view is read: the rows come from the decoder.
            var shape = new TRef { Type = DataType.F32, Dims = [_n, _k], Strides = [_k, 1], Buf = codes.Buf };
            _gemm = new MatMulOp(x, shape, y, WeightFormat.F32, intDot: false, decoder: DecodeScaledRow);
        }
    }

    /// <inheritdoc/>
    public override void Dispose() => _gemm?.Dispose();

    public override void Run(RunParameters p)
    {
        _m = _x.Rows(p);
        if (_m == 0)
        {
            return;
        }

        _scaleValues ??= DecodeScales();
        if (_widen && _widenedBooks is null)
        {
            WidenBooks();
        }

        if (_gemm is not null && _m >= s_gemmMinRows)
        {
            _gemm.Run(p);
            return;
        }

        // Without vector dots of f32 rows (Simd.Dot4 on the x86 v128 tier) the register kernels win at any row count.
        _registers = _kernel is not null && (_m <= SingleRows || !(CpuIsa.Use256 || CpuIsa.UseNeon));
        if (_registers && _scaleActivations)
        {
            ScaleActivations();
        }

        _blocks = (_n + RowBlock - 1) / RowBlock;
        int tasks = CpuParallel.Chunks(_blocks * _k * Math.Max(1, _m / 4), 16384);
        tasks = (int)Math.Min(tasks, _blocks);
        _blocksPerTask = (_blocks + tasks - 1) / tasks;
        int caches = CpuTopology.LastLevelCaches;
        _warm = _registers && _m <= SingleRows && caches > 1 && DiagnosticSwitches.CodebookWarm;
        if (_warm)
        {
            if (_warmed.Length < caches * CounterStride)
            {
                _warmed = new long[caches * CounterStride];
            }
            else
            {
                Array.Clear(_warmed);
            }
        }

        CpuParallel.For((int)((_blocks + _blocksPerTask - 1) / _blocksPerTask), _body, _warm ? caches : 1);
    }

    /// <summary>Scales the activation rows for the f16 register kernels.</summary>
    private void ScaleActivations()
    {
        if (t_scaled is null || t_scaled.Length < _m * _k)
        {
            t_scaled = GC.AllocateUninitializedArray<float>((int)(_m * _k), pinned: true);
        }

        if (_rowFactors.Length < _m)
        {
            _rowFactors = new float[_m];
        }

        _scaled = (float*)Unsafe.AsPointer(ref t_scaled[0]);
        for (long t = 0; t < _m; t++)
        {
            _rowFactors[t] = CodebookKernels.ScaleActivations(_x.F(t), _scaled + t * _k, _k);
        }
    }

    /// <summary>The scales as f32, rounded to the codebook type as the reference dequantization reads them.</summary>
    private float[] DecodeScales()
    {
        long count = _codes.Dims[0];
        var values = new float[count];
        for (long i = 0; i < count; i++)
        {
            float s = _scales.Type == DataType.F32 ? ((float*)_scales.P)[i] : _scales.Type == DataType.BF16
                ? BitConverter.Int32BitsToSingle(((ushort*)_scales.P)[i] << 16) : (float)BitConverter.UInt16BitsToHalf(((ushort*)_scales.P)[i]);
            values[i] = _bf16 ? RoundBf16(s) : (float)(Half)s;
        }

        return values;
    }

    private static float RoundBf16(float value)
    {
        if (float.IsNaN(value))
        {
            return value;
        }

        uint bits = BitConverter.SingleToUInt32Bits(value);
        return BitConverter.UInt32BitsToSingle((bits + 0x7FFFu + ((bits >> 16) & 1)) & 0xFFFF0000u);
    }

    /// <summary>The register kernels for this weight, or null (other input groups than eight, odd entry sizes, the scalar tier).</summary>
    private (DotKernel? Dot, DecodeKernel? Decode) SelectKernels()
    {
        if (!CpuIsa.Use128 || _inGroup != 8 || !BitOperations.IsPow2(_outGroup))
        {
            return default;
        }

        if (_codeBytes == 4)
        {
            return SelectKernels<CodebookCodes.Masked32>();
        }

        return _codeBytes == 2
            ? _codebookSize == 65536 ? SelectKernels<CodebookCodes.Full16>() : SelectKernels<CodebookCodes.Masked16>()
            : _codebookSize == 256 ? SelectKernels<CodebookCodes.Full8>() : SelectKernels<CodebookCodes.Masked8>();
    }

    private (DotKernel? Dot, DecodeKernel? Decode) SelectKernels<TCodes>()
        where TCodes : struct, ICodebookCodes =>
        _widen ? SelectKernels<TCodes, CodebookValues.Single>()
        : _bf16 ? SelectKernels<TCodes, CodebookValues.BFloat>()
        : SelectKernels<TCodes, CodebookValues.Half>();

    private (DotKernel? Dot, DecodeKernel? Decode) SelectKernels<TCodes, TValues>()
        where TCodes : struct, ICodebookCodes
        where TValues : struct, ICodebookValues
    {
        // Widened f32 vectors are memory operands of 256-bit multiply-adds; 512-bit ones would first join two of them.
        DotKernel dot = CpuIsa.Use512 && !_widen ? CodebookKernels.Dot4x512<TCodes, TValues>
            : CpuIsa.Use256 ? CodebookKernels.Dot4x256<TCodes, TValues>
            : CodebookKernels.Dot4x128<TCodes, TValues>;
        return (dot, CodebookKernels.Decode<TCodes, TValues>);
    }

    /// <summary>The codebooks as f32, on a cache line.</summary>
    private void WidenBooks()
    {
        long count = _codebookCount * _codebookSize * _outGroup * _inGroup;
        var values = GC.AllocateUninitializedArray<float>((int)count + 16, pinned: true);
        float* aligned = (float*)(((nint)Unsafe.AsPointer(ref values[0]) + 63) & ~63);
        Widen((ushort*)_books.P, aligned, count);
        _widened = aligned;
        _widenedBooks = values;
    }

    private void Body(int task)
    {
        long first = task * _blocksPerTask;
        long last = Math.Min(_blocks, first + _blocksPerTask);
        if (_warm)
        {
            Warm();
        }

        if (_registers)
        {
            RunRegisters(first, last);
        }
        else
        {
            RunScratch(first, last);
        }
    }

    /// <summary>
    /// Reads slices of the codebooks that no other thread of this last-level cache has read in this product (plain loads: they measured
    /// faster than prefetch instructions on the EPYC 7663), so the random vector reads that follow hit the cache.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Warm()
    {
        ref long next = ref _warmed[CpuTopology.CurrentLastLevelCache() * CounterStride];
        byte* books = _widen ? (byte*)_widened : _books.P;
        long slices = (_bookBytes + WarmSliceBytes - 1) / WarmSliceBytes;
        long slice;
        while (Volatile.Read(ref next) < slices && (slice = Interlocked.Increment(ref next) - 1) < slices)
        {
            byte* p = books + slice * WarmSliceBytes;
            long bytes = Math.Min(WarmSliceBytes, _bookBytes - slice * WarmSliceBytes);
            long sum = 0;
            for (long o = 0; o < bytes; o += 64)
            {
                sum += *(long*)(p + o);
            }

            t_warmSink = sum;
        }
    }

    /// <summary>The weight without its rows (<see cref="SetRows"/>), as the register kernels read it.</summary>
    private CodebookRows Layout()
    {
        long vectorBytes = VectorBytes;
        return new CodebookRows
        {
            Groups = (nint)_inGroups,
            Codebooks = (nint)_codebookCount,
            BookBytes = (nint)(_codebookSize * _outGroup * vectorBytes),
            EntryShift = BitOperations.Log2((ulong)(_outGroup * vectorBytes)),
            Mask = (nuint)(_codebookSize - 1),
        };
    }

    private long VectorBytes => _inGroup * (_widen ? sizeof(float) : sizeof(ushort));

    /// <summary>Selects the block of weight rows from <paramref name="row0"/>; a short last block repeats its last row.</summary>
    private void SetRows(ref CodebookRows rows, long row0, int count)
    {
        byte* books = _widen ? (byte*)_widened : _books.P;
        for (int r = 0; r < RowBlock; r++)
        {
            long row = row0 + Math.Min(r, count - 1);
            rows.Codes[r] = (long)(_codes.P + row / _outGroup * _inGroups * _codebookCount * _codeBytes);
            rows.Books[r] = (long)(books + row % _outGroup * VectorBytes);
        }
    }

    /// <summary>Every activation row times the weight row blocks <paramref name="first"/> .. <paramref name="last"/>, decoded in registers.</summary>
    private void RunRegisters(long first, long last)
    {
        float* res = stackalloc float[RowBlock];
        var rows = Layout();
        for (long block = first; block < last; block++)
        {
            long row0 = block * RowBlock;
            int count = (int)Math.Min(RowBlock, _n - row0);
            SetRows(ref rows, row0, count);
            for (long t = 0; t < _m; t++)
            {
                float* y = (float*)_y.P + t * _n;
                _kernel!(_scaleActivations ? _scaled + t * _k : _x.F(t), in rows, res);
                float factor = _scaleActivations ? _rowFactors[t] : 1;
                for (int r = 0; r < count; r++)
                {
                    y[row0 + r] = res[r] * factor * _scaleValues![(row0 + r) / _outGroup];
                }
            }
        }
    }

    /// <summary>Every activation row times the weight row blocks <paramref name="first"/> .. <paramref name="last"/>, decoded into f32 scratch.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RunScratch(long first, long last)
    {
        long chunkGroups = Math.Max(1, ScratchColumns / _inGroup);
        long width = chunkGroups * _inGroup;
        if (t_rows is null || t_rows.Length < RowBlock * width)
        {
            t_rows = GC.AllocateUninitializedArray<float>((int)(RowBlock * width), pinned: true);
        }

        fixed (float* rows = t_rows)
        {
            float* res = stackalloc float[2 * RowBlock];
            var layout = Layout();
            for (long block = first; block < last; block++)
            {
                long row0 = block * RowBlock;
                int count = (int)Math.Min(RowBlock, _n - row0);
                SetRows(ref layout, row0, count);
                for (long g0 = 0; g0 < _inGroups; g0 += chunkGroups)
                {
                    long groups = Math.Min(chunkGroups, _inGroups - g0);
                    long columns = groups * _inGroup;
                    for (int r = 0; r < RowBlock; r++)
                    {
                        if (_decode is not null)
                        {
                            _decode(in layout, r, (nint)g0, (nint)groups, rows + r * width);
                        }
                        else
                        {
                            DecodeRow(row0 + Math.Min(r, count - 1), g0, groups, rows + r * width);
                        }
                    }

                    int pair;
                    for (long t = 0; t < _m; t += pair)
                    {
                        pair = _m > SingleRows && t + 1 < _m ? 2 : 1;
                        float* x0 = _x.F(t) + g0 * _inGroup;
                        if (pair == 2)
                        {
                            Simd.Dot4x2(x0, _x.F(t + 1) + g0 * _inGroup, rows, rows + width, rows + 2 * width, rows + 3 * width, columns, res);
                        }
                        else
                        {
                            Simd.Dot4(x0, rows, rows + width, rows + 2 * width, rows + 3 * width, columns, res);
                        }

                        for (int p = 0; p < pair; p++)
                        {
                            float* y = (float*)_y.P + (t + p) * _n + row0;
                            for (int r = 0; r < count; r++)
                            {
                                y[r] = g0 == 0 ? res[p * RowBlock + r] : y[r] + res[p * RowBlock + r];
                            }
                        }
                    }
                }

                for (long t = 0; t < _m; t++)
                {
                    float* y = (float*)_y.P + t * _n + row0;
                    for (int r = 0; r < count; r++)
                    {
                        y[r] *= _scaleValues![(row0 + r) / _outGroup];
                    }
                }
            }
        }
    }

    /// <summary>A part of weight row <paramref name="row"/> with its scale, for the dense GEMM's panels.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void DecodeScaledRow(long row, long first, int count, float* dst)
    {
        long g0 = first / _inGroup;
        long groups = count / _inGroup;
        if (_decode is not null)
        {
            var layout = Layout();
            layout.Codes[0] = (long)(_codes.P + row / _outGroup * _inGroups * _codebookCount * _codeBytes);
            layout.Books[0] = (long)((_widen ? (byte*)_widened : _books.P) + row % _outGroup * VectorBytes);
            _decode(in layout, 0, (nint)g0, (nint)groups, dst);
        }
        else
        {
            DecodeRow(row, g0, groups, dst);
        }

        float scale = _scaleValues![row / _outGroup];
        var scales = new Vector<float>(scale);
        int i = 0;
        for (; i + Vector<float>.Count <= count; i += Vector<float>.Count)
        {
            (Vector.Load(dst + i) * scales).Store(dst + i);
        }

        for (; i < count; i++)
        {
            dst[i] *= scale;
        }
    }

    /// <summary>
    /// Writes <paramref name="groups"/> input groups from <paramref name="g0"/> of weight row <paramref name="row"/> without its scale: the
    /// codebook sum of every group (the form without register kernels).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void DecodeRow(long row, long g0, long groups, float* dst)
    {
        long outGroup = row / _outGroup;
        long within = row % _outGroup;
        long mask = _codebookSize - 1;
        byte* codes = _codes.P + (outGroup * _inGroups + g0) * _codebookCount * _codeBytes;
        for (long c = 0; c < _codebookCount; c++)
        {
            long book = (c * _codebookSize * _outGroup + within) * _inGroup;
            for (long g = 0; g < groups; g++)
            {
                long entry = book + (ReadCode(codes, g * _codebookCount + c) & mask) * _outGroup * _inGroup;
                Add(entry, dst + g * _inGroup, accumulate: c > 0);
            }
        }
    }

    /// <summary>Writes or adds the codebook vector at value <paramref name="entry"/> of the codebooks.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void Add(long entry, float* dst, bool accumulate)
    {
        for (long b = 0; b < _inGroup; b++)
        {
            float v = _widen ? _widened[entry + b]
                : _bf16 ? Simd.BFloatToFloat(((ushort*)_books.P)[entry + b]) : Simd.HalfToFloat(((ushort*)_books.P)[entry + b]);
            dst[b] = accumulate ? dst[b] + v : v;
        }
    }

    private void Widen(ushort* src, float* dst, long n)
    {
        if (_bf16)
        {
            Simd.BFloatToFloat(src, dst, n);
        }
        else
        {
            Simd.HalfToFloat(src, dst, n);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private long ReadCode(byte* codes, long index) => _codeBytes switch
    {
        1 => codes[index],
        2 => ((ushort*)codes)[index],
        _ => ((uint*)codes)[index],
    };
}
