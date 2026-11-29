using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// <see cref="BinaryOp"/> over short rows at pixel strides (#310): channel ranges of a channels-last concat buffer (16 of
/// 48 floats per pixel), broadcast operands and an outer dim that wraps inside a chunk. The odometer row walk must match a
/// scalar reference for every row, including the chunk starts it decomposes and the carries between them.
/// </summary>
public unsafe class BinaryStridedTests
{
    [Theory]
    [InlineData(1, 160, 160, 16, 48, false)]
    [InlineData(2, 37, 29, 16, 48, false)]
    [InlineData(3, 7, 300, 8, 24, true)]
    [InlineData(2, 64, 1, 5, 11, true)]
    public void PixelStridedRowsMatchScalar(int n, int h, int w, int c, int pixelStride, bool broadcastB)
    {
        long ya = (long)n * h * w * pixelStride;
        var a = Kit.Rand((int)ya, 71);
        var b = Kit.Rand(broadcastB ? c : n * h * w * c, 72);
        var y = new float[ya + c];
        Array.Fill(y, float.NaN);
        long[] cl = [(long)h * w * pixelStride, (long)w * pixelStride, pixelStride, 1];
        fixed (float* pa = a, pb = b, py = y)
        {
            var ta = Ref(pa, a.Length, [n, h, w, c], cl, pixelStride - c); // the last channel range of a concat
            var tb = broadcastB
                ? Ref(pb, b.Length, [c], [1], 0)
                : Ref(pb, b.Length, [n, h, w, c], [(long)h * w * c, (long)w * c, c, 1], 0);
            var ty = Ref(py, y.Length, [n, h, w, c], cl, c); // a middle channel range
            new BinaryOp(BinaryKind.Add, ta, tb, ty).Run(Kit.P(1));
        }

        for (long i = 0; i < y.Length; i++)
        {
            long px = i / pixelStride;
            long ch = i % pixelStride - c;
            if (px < (long)n * h * w && ch >= 0 && ch < c)
            {
                float e = a[px * pixelStride + pixelStride - c + ch] + b[broadcastB ? ch : px * c + ch];
                Assert.True(e == y[i], $"pixel {px} channel {ch}: {y[i]} != {e}");
            }
            else
            {
                Assert.True(float.IsNaN(y[i]), $"element {i} outside the channel range written");
            }
        }
    }

    /// <summary>
    /// Benchmark (<c>SHARPLIGHT_BENCH=1</c>, #310): yolov10n's 160x160 C2f shortcut Add (16 channels) with a, y at the concat's
    /// 48-float pixel stride versus all-dense operands, best of 300 runs on <c>SHARPLIGHT_CPU_THREADS</c> threads.
    /// </summary>
    [Fact]
    public void ShortcutAddBench()
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH") == "1", "set SHARPLIGHT_BENCH=1 to run benchmarks");
        const int h = 160, w = 160, c = 16;
        foreach (int stride in new[] { 16, 48 })
        {
            var a = Kit.Rand(h * w * stride, 71);
            var b = Kit.Rand(h * w * c, 72);
            var y = new float[h * w * stride];
            long[] cl = [(long)h * w * stride, (long)w * stride, stride, 1];
            fixed (float* pa = a, pb = b, py = y)
            {
                var op = new BinaryOp(
                    BinaryKind.Add, Ref(pa, a.Length, [1, h, w, c], cl, stride - c),
                    Ref(pb, b.Length, [1, h, w, c], [(long)h * w * c, (long)w * c, c, 1], 0),
                    Ref(py, y.Length, [1, h, w, c], cl, stride == c ? 0 : c));
                var p = Kit.P(1);
                double best = double.MaxValue;
                for (int i = 0; i < 300; i++)
                {
                    long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                    op.Run(p);
                    best = Math.Min(best, System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalSeconds);
                }
                Console.Error.WriteLine($"Binary.Add 1x{h}x{w}x{c} pixel stride {stride}: {best * 1e6:F1} us ({CpuParallel.Threads} threads)");
            }
        }
    }

    private static TRef Ref(float* p, long length, long[] dims, long[] strides, long offset) => new()
    {
        Type = DataType.F32,
        Dims = dims,
        Strides = strides,
        Buf = new Buf { Bytes = length * 4, Ptr = (byte*)p },
        Offset = offset,
        P = (byte*)(p + offset),
    };
}
