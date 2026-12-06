using Sharplight.Shaders.Lowering;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// How the GPU Dft runs per length (#1242): one workgroup where the 2/3/5/7-smooth row fits the workgroup memory, a four-step FFT through
/// a global scratch row beyond that, Bluestein's chirp-z over a smooth size ≥ 2L − 1 for larger prime factors; and the host f64 FFT that
/// builds Bluestein's constant spectrum. No device.
/// </summary>
public sealed class FftShapeTests
{
    private const long Metal = 32 * 1024;
    private const long Nvidia = 48 * 1024;
    private const long Small = 16 * 1024;

    [Theory]
    [InlineData(400, Metal, 400, 0, false)]
    [InlineData(2048, Metal, 2048, 0, false)]
    [InlineData(3072, Nvidia, 3072, 0, false)]
    [InlineData(4096, Metal, 4096, 64, false)]
    [InlineData(4096, Nvidia, 4096, 64, false)]
    [InlineData(2048, Small, 2048, 32, false)]
    [InlineData(6000, Metal, 6000, 75, false)]
    [InlineData(65536, Small, 65536, 256, false)]
    [InlineData(1018, Metal, 2048, 0, true)]
    [InlineData(1210, Nvidia, 2430, 0, true)]
    [InlineData(1210, Metal, 2430, 45, true)]
    [InlineData(2003, Metal, 4032, 63, true)]
    [InlineData(65521, Small, 131072, 256, true)]
    public void PicksTheFftForm(long length, long sharedMemory, long size, long columns, bool bluestein)
    {
        var shape = GraphLowerer.FftShapeFor(length, sharedMemory);
        Assert.NotNull(shape);
        Assert.Equal(size, shape.Value.Size);
        Assert.Equal(columns, shape.Value.Columns);
        Assert.Equal(columns == 0 ? 0 : size / columns, shape.Value.RowLength);
        Assert.Equal(bluestein, shape.Value.Bluestein);
        Assert.True(shape.Value.RowLength <= GraphLowerer.FftMaxLength(sharedMemory));
        Assert.True(shape.Value.Size <= GraphLowerer.FftMaxLength(sharedMemory) || shape.Value.Columns <= GraphLowerer.FftMaxLength(sharedMemory));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(65537)]
    public void LeavesOtherLengthsToTheDirectTransform(long length) => Assert.Null(GraphLowerer.FftShapeFor(length, Metal));

    [Theory]
    [InlineData(2430)]
    [InlineData(4032)]
    [InlineData(49)]
    public void HostFftMatchesTheDirectSum(int size)
    {
        var rng = new Random(size);
        double[] re = [.. Enumerable.Range(0, size).Select(_ => rng.NextDouble() - 0.5)];
        double[] im = [.. Enumerable.Range(0, size).Select(_ => rng.NextDouble() - 0.5)];
        var (fr, fi) = GraphLowerer.HostFft(re, im);
        foreach (int k in new[] { 0, 1, 7, size / 2, size - 1 })
        {
            double sr = 0;
            double si = 0;
            for (int n = 0; n < size; n++)
            {
                double turn = -2.0 * ((long)n * k % size) / size;
                sr += (re[n] * double.CosPi(turn)) - (im[n] * double.SinPi(turn));
                si += (re[n] * double.SinPi(turn)) + (im[n] * double.CosPi(turn));
            }

            Assert.Equal(sr, fr[k], 1e-9);
            Assert.Equal(si, fi[k], 1e-9);
        }
    }
}
