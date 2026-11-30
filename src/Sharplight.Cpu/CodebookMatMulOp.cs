using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.X86;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Cpu;

/// <summary>
/// Additive codebook (AQLM) matrix product (<see cref="Graph.StandardOps.CodebookMatMul"/>): each task decodes four weight rows from
/// the codes into f32 scratch (the codebook sum per input group) and multiplies every activation row with them; the output group's
/// scale is applied to the dot product. The weights are never stored dense.
/// </summary>
internal sealed unsafe class CodebookMatMulOp : CpuOp
{
    /// <summary>Weight rows decoded and multiplied together.</summary>
    private const int RowBlock = 4;

    /// <summary>Input groups ahead of the decode whose codebook vectors are prefetched (one codebook).</summary>
    private const int PrefetchGroups = 16;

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
    private float[]? _scaleValues;
    private long _m;
    private long _blocksPerTask;
    private long _blocks;

    [ThreadStatic]
    private static float[]? t_rows;

    [ThreadStatic]
    private static ushort[]? t_bits;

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
        _body = Body;
    }

    public override void Run(RunParameters p)
    {
        _m = _x.Rows(p);
        if (_m == 0)
        {
            return;
        }

        _scaleValues ??= DecodeScales();
        _blocks = (_n + RowBlock - 1) / RowBlock;
        int tasks = CpuParallel.Chunks(_blocks * _k * Math.Max(1, _m / 4), 16384);
        tasks = (int)Math.Min(tasks, _blocks);
        _blocksPerTask = (_blocks + tasks - 1) / tasks;
        CpuParallel.For((int)((_blocks + _blocksPerTask - 1) / _blocksPerTask), _body);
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

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Body(int task)
    {
        long first = task * _blocksPerTask;
        long last = Math.Min(_blocks, first + _blocksPerTask);
        if (t_rows is null || t_rows.Length < RowBlock * _k)
        {
            t_rows = GC.AllocateUninitializedArray<float>((int)(RowBlock * _k), pinned: true);
            t_bits = GC.AllocateUninitializedArray<ushort>((int)_k, pinned: true);
        }

        fixed (float* rows = t_rows)
        fixed (ushort* bits = t_bits)
        {
            float* res = stackalloc float[RowBlock];
            for (long block = first; block < last; block++)
            {
                long row0 = block * RowBlock;
                int count = (int)Math.Min(RowBlock, _n - row0);
                for (int r = 0; r < count; r++)
                {
                    DecodeRow(row0 + r, rows + r * _k, bits);
                }

                for (long t = 0; t < _m; t++)
                {
                    float* x = _x.F(t);
                    float* y = (float*)_y.P + t * _n + row0;
                    if (count == RowBlock)
                    {
                        Simd.Dot4(x, rows, rows + _k, rows + 2 * _k, rows + 3 * _k, _k, res);
                        for (int r = 0; r < RowBlock; r++)
                        {
                            y[r] = res[r] * _scaleValues![(row0 + r) / _outGroup];
                        }
                    }
                    else
                    {
                        for (int r = 0; r < count; r++)
                        {
                            y[r] = Simd.Dot(x, rows + r * _k, _k) * _scaleValues![(row0 + r) / _outGroup];
                        }
                    }
                }
            }
        }
    }

    /// <summary>Writes weight row <paramref name="row"/> without its scale: the codebook sum of every input group.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void DecodeRow(long row, float* dst, ushort* bits)
    {
        long outGroup = row / _outGroup;
        long within = row % _outGroup;
        long mask = _codebookSize - 1;
        ushort* books = (ushort*)_books.P;
        byte* codes = _codes.P + outGroup * _inGroups * _codebookCount * _codeBytes;
        long vectorStride = _outGroup * _inGroup;
        if (_codebookCount == 1)
        {
            // One codebook: gather the selected vectors' bits, then widen the row at once.
            ushort* src = books + within * _inGroup;
            for (long g = 0; g < _inGroups; g++)
            {
                if (g + PrefetchGroups < _inGroups)
                {
                    // The vectors are random reads from a table larger than L2: ask for them a few groups ahead.
                    Prefetch(src + (ReadCode(codes, g + PrefetchGroups) & mask) * vectorStride);
                }

                long code = ReadCode(codes, g) & mask;
                ushort* v = src + code * vectorStride;
                ushort* d = bits + g * _inGroup;
                if (_inGroup == 8)
                {
                    *(ulong*)d = *(ulong*)v;
                    *(ulong*)(d + 4) = *(ulong*)(v + 4);
                }
                else
                {
                    for (long b = 0; b < _inGroup; b++)
                    {
                        d[b] = v[b];
                    }
                }
            }

            Widen(bits, dst, _k);
            return;
        }

        float* part = stackalloc float[(int)_inGroup];
        for (long g = 0; g < _inGroups; g++)
        {
            float* d = dst + g * _inGroup;
            for (long c = 0; c < _codebookCount; c++)
            {
                long code = ReadCode(codes, g * _codebookCount + c) & mask;
                Widen(books + ((c * _codebookSize + code) * _outGroup + within) * _inGroup, c == 0 ? d : part, _inGroup);
                if (c > 0)
                {
                    for (long b = 0; b < _inGroup; b++)
                    {
                        d[b] += part[b];
                    }
                }
            }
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
    private static void Prefetch(void* address)
    {
        // Arm64 has no prefetch intrinsic in .NET: there the decode's own read brings the line.
        if (Sse.IsSupported)
        {
            Sse.Prefetch0(address);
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
