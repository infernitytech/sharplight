using System.Diagnostics;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// <see cref="CodebookMatMulOp"/> (AQLM products) against a scalar reference over code widths, codebook shapes, element types and row
/// counts; <c>SHARPLIGHT_BENCH=1</c> times one-row products ([2048 x 5632]) per codebook shape.
/// </summary>
public unsafe class CodebookMatMulTests
{
    public static TheoryData<int, int, int, int, int, int, bool> Shapes() => new()
    {
        // codebooks, size, code bytes, out group, n, in groups (of eight), bf16
        { 1, 65536, 2, 1, 37, 35, false },
        { 1, 65536, 2, 1, 32, 64, true },
        { 1, 65536, 4, 1, 8, 33, false },
        { 1, 1024, 2, 1, 37, 35, false },
        { 1, 4096, 2, 2, 22, 34, false },
        { 2, 256, 1, 1, 41, 259, false },
        { 2, 256, 1, 1, 41, 33, true },
        { 4, 64, 1, 2, 22, 36, false },
        { 2, 4096, 2, 1, 13, 130, false },
        { 2, 4096, 2, 4, 20, 31, true },
        { 8, 256, 1, 1, 9, 5, false },
        { 1, 4096, 2, 3, 21, 17, false },
    };

    [Theory]
    [MemberData(nameof(Shapes))]
    public void MatchesScalarReference(int codebooks, int size, int codeBytes, int outGroup, int n, int groups, bool bf16)
    {
        Check(codebooks, size, codeBytes, outGroup, n, groups, inGroup: 8, bf16, 1);
        Check(codebooks, size, codeBytes, outGroup, n, groups, inGroup: 8, bf16, 1e-30f);
        Check(codebooks, size, codeBytes, outGroup, n, groups, inGroup: 8, bf16, 1e9f);
    }

    [Fact]
    public void OtherInputGroups()
    {
        Check(codebooks: 2, size: 256, codeBytes: 1, outGroup: 1, n: 10, groups: 300, inGroup: 4, bf16: false, 1);

        // Groups that do not divide the GEMM's K blocks keep the row-block dots.
        Check(codebooks: 2, size: 256, codeBytes: 1, outGroup: 1, n: 34, groups: 100, inGroup: 6, bf16: false, 1);
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void VerificationRowsMatchSingleRows(int codebooks, int size, int codeBytes, int outGroup, int n, int groups, bool bf16)
    {
        foreach (int m in new[] { 2, 3, 4 })
        {
            using var product = new Product(codebooks, size, codeBytes, outGroup, n, groups, 8, bf16, m, 1);
            product.Run();
            for (int t = 0; t < m; t++)
            {
                Assert.Equal(product.SingleRow(t), product.Row(t));
            }
        }
    }

    [Fact]
    public void OneRowTime()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        foreach (var (codebooks, size, codeBytes) in new[] { (1, 65536, 2), (1, 4096, 2), (1, 256, 1), (2, 256, 1), (4, 256, 1), (2, 4096, 2), (2, 65536, 2) })
        {
            foreach (int m in new[] { 1, 2, 4, 8, 13, 16, 24, 32, 40, 48, 64, 96, 128, 256 })
            {
                using var product = new Product(codebooks, size, codeBytes, 1, 2048, 704, 8, false, m, 1);
                var times = new double[50];
                for (int i = 0; i < times.Length; i++)
                {
                    long t0 = Stopwatch.GetTimestamp();
                    product.Run();
                    times[i] = Stopwatch.GetElapsedTime(t0).TotalMicroseconds;
                }

                Array.Sort(times);
                Console.Error.WriteLine($"{CpuIsa.Name(CpuIsa.Level)} {CpuParallel.Threads} threads, {codebooks}x{size} [2048 x 5632], {m} rows: {times[0]:F0} us (median {times[times.Length / 2]:F0})");
            }
        }
    }

    private static void Check(int codebooks, int size, int codeBytes, int outGroup, int n, int groups, int inGroup, bool bf16, float magnitude)
    {
        foreach (int m in new[] { 1, 2, 5, 9, 33 })
        {
            using var product = new Product(codebooks, size, codeBytes, outGroup, n, groups, inGroup, bf16, m, magnitude);
            product.Run();
            product.AssertMatchesReference();
        }
    }

    private sealed class Product : IDisposable
    {
        private readonly List<nint> _buffers = [];
        private readonly TRef _x;
        private readonly TRef _codes;
        private readonly TRef _books;
        private readonly TRef _scales;
        private readonly TRef _y;
        private readonly CodebookMatMulOp _op;

        public Product(int codebooks, int size, int codeBytes, int outGroup, int n, int groups, int inGroup, bool bf16, int m, float magnitude)
        {
            var random = new Random(520);
            var valueType = bf16 ? DataType.BF16 : DataType.F16;
            _x = Tensor(DataType.F32, m, groups * inGroup);
            _codes = Tensor(codeBytes == 1 ? DataType.I8 : codeBytes == 2 ? DataType.I16 : DataType.I32, n / outGroup, groups, codebooks);
            _books = Tensor(valueType, codebooks, size, outGroup, inGroup);
            _scales = Tensor(valueType, n / outGroup);
            _y = Tensor(DataType.F32, m, n);
            for (long i = 0; i < _x.MaxElements; i++)
            {
                ((float*)_x.P)[i] = ((float)random.NextDouble() * 2 - 1) * magnitude;
            }

            for (long i = 0; i < _codes.MaxElements * codeBytes; i++)
            {
                // The bits above the codebook width are noise: the product masks them.
                _codes.P[i] = (byte)random.Next(256);
            }

            foreach (var t in new[] { _books, _scales })
            {
                for (long i = 0; i < t.MaxElements; i++)
                {
                    // Every 37th value is an f16 subnormal.
                    float v = (float)(random.NextDouble() * 2 - 1) * (i % 37 == 36 ? 3e-5f : 1);
                    ((ushort*)t.P)[i] = bf16 ? Simd.FloatToBFloat(v) : Simd.FloatToHalf(v);
                }
            }

            _op = new CodebookMatMulOp(_x, _codes, _books, _scales, _y);
        }

        public void Run() => _op.Run(new RunParameters());

        public float[] Row(int t) => new ReadOnlySpan<float>((float*)_y.P + t * _y.Dims[1], (int)_y.Dims[1]).ToArray();

        /// <summary>The product of activation row <paramref name="t"/> alone.</summary>
        public float[] SingleRow(int t)
        {
            var x = Tensor(DataType.F32, 1, _x.Dims[1]);
            var y = Tensor(DataType.F32, 1, _y.Dims[1]);
            new ReadOnlySpan<float>(_x.F(t), (int)_x.Dims[1]).CopyTo(new Span<float>((float*)x.P, (int)_x.Dims[1]));
            new CodebookMatMulOp(x, _codes, _books, _scales, y).Run(new RunParameters());
            return new ReadOnlySpan<float>((float*)y.P, (int)y.Dims[1]).ToArray();
        }

        public void AssertMatchesReference()
        {
            long k = _x.Dims[1];
            long n = _y.Dims[1];
            long codebooks = _books.Dims[0];
            long size = _books.Dims[1];
            long outGroup = _books.Dims[2];
            long inGroup = _books.Dims[3];
            for (long t = 0; t < _x.Dims[0]; t++)
            {
                for (long row = 0; row < n; row++)
                {
                    double sum = 0;
                    double absolute = 0;
                    for (long g = 0; g < k / inGroup; g++)
                    {
                        for (long c = 0; c < codebooks; c++)
                        {
                            long index = (row / outGroup * (k / inGroup) + g) * codebooks + c;
                            long code = (_codes.Type.BlockBytes == 1 ? _codes.P[index]
                                : _codes.Type.BlockBytes == 2 ? ((ushort*)_codes.P)[index] : ((uint*)_codes.P)[index]) & (size - 1);
                            for (long b = 0; b < inGroup; b++)
                            {
                                double term = (double)((float*)_x.P)[t * k + g * inGroup + b]
                                    * Value(_books, ((c * size + code) * outGroup + row % outGroup) * inGroup + b);
                                sum += term;
                                absolute += Math.Abs(term);
                            }
                        }
                    }

                    double scale = Value(_scales, row / outGroup);
                    double error = Math.Abs(((float*)_y.P)[t * n + row] - sum * scale);
                    Assert.True(error <= 2e-6 * absolute * Math.Abs(scale), $"row {row} of {t}: {((float*)_y.P)[t * n + row]} instead of {sum * scale}");
                }
            }
        }

        public void Dispose()
        {
            foreach (nint buffer in _buffers)
            {
                Mem.Free((byte*)buffer);
            }
        }

        private static float Value(TRef t, long index)
        {
            ushort bits = ((ushort*)t.P)[index];
            return t.Type == DataType.BF16 ? Simd.BFloatToFloat(bits) : Simd.HalfToFloat(bits);
        }

        private TRef Tensor(DataType type, params long[] dims)
        {
            long bytes = dims.Aggregate(1L, (a, b) => a * b) * type.BlockBytes;
            byte* p = Mem.Alloc(bytes, true);
            _buffers.Add((nint)p);
            return new TRef { Type = type, Dims = dims, Strides = TRef.RowMajor(dims), Buf = new Buf { Ptr = p, Bytes = bytes }, P = p };
        }
    }
}
