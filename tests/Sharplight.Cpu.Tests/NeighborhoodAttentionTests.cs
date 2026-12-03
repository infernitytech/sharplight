using Sharplight.Graph;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// NeighborhoodAttention2D (#1280) against a float64 reference over the windows of <see cref="NeighborhoodWindows.Keys"/> / <see cref="NeighborhoodWindows.Biases"/>
/// (the gathers DiNAT used before the fused op): plain and dilated grids, lengths that the dilation does not divide, the smallest grid (kernel × dilation).
/// </summary>
public class NeighborhoodAttentionTests
{
    [Theory]
    [InlineData(9, 11, 3, 1, 2, 8)]
    [InlineData(7, 7, 7, 1, 1, 16)]
    [InlineData(14, 13, 5, 2, 3, 4)]
    [InlineData(23, 17, 3, 5, 2, 8)]
    [InlineData(15, 15, 5, 3, 2, 32)]
    [InlineData(22, 25, 7, 3, 2, 32)]
    public void MatchesTheGatheredWindows(int height, int width, int kernel, int dilation, int heads, int dim)
    {
        int n = height * width;
        int c = heads * dim;
        int side = (2 * kernel) - 1;
        var qd = Kit.Rand(n * c, 1);
        var kd = Kit.Rand(n * c, 2);
        var vd = Kit.Rand(n * c, 3);
        var rd = Kit.Rand(heads * side * side, 4);
        float scale = 1f / MathF.Sqrt(dim);

        var tg = new TestGraph();
        var q = tg.InF("q", n, c);
        var k = tg.InF("k", n, c);
        var v = tg.InF("v", n, c);
        var rpb = tg.InF("rpb", heads, side, side);
        tg.B.Output("y", tg.B.Emit1("NeighborhoodAttention2D", [q, k, v, rpb], Attributes.From(("height", (long)height), ("width", (long)width),
            ("kernel", (long)kernel), ("dilation", (long)dilation), ("heads", (long)heads), ("scale", scale))));
        using var m = Kit.Compile(tg.B.Build());
        Kit.Set(m, q, qd);
        Kit.Set(m, k, kd);
        Kit.Set(m, v, vd);
        Kit.Set(m, rpb, rd);
        var p = Kit.P(1);
        m.Run(p);
        var y = Kit.Out(m, "y", p);

        int kk = kernel * kernel;
        var keys = NeighborhoodWindows.Keys(height, width, kernel, dilation, 0, n);
        var biases = NeighborhoodWindows.Biases(height, width, kernel, dilation, 0, n);
        var expected = new float[n * c];
        var scores = new double[kk];
        for (int i = 0; i < n; i++)
        {
            for (int h = 0; h < heads; h++)
            {
                double max = double.NegativeInfinity;
                for (int t = 0; t < kk; t++)
                {
                    int key = keys[(i * kk) + t];
                    double s = 0;
                    for (int d = 0; d < dim; d++)
                    {
                        s += (double)qd[(i * c) + (h * dim) + d] * kd[(key * c) + (h * dim) + d];
                    }

                    scores[t] = (s * scale) + rd[(h * side * side) + biases[(i * kk) + t]];
                    max = Math.Max(max, scores[t]);
                }

                double sum = 0;
                for (int t = 0; t < kk; t++)
                {
                    scores[t] = Math.Exp(scores[t] - max);
                    sum += scores[t];
                }

                for (int d = 0; d < dim; d++)
                {
                    double acc = 0;
                    for (int t = 0; t < kk; t++)
                    {
                        acc += scores[t] * vd[(keys[(i * kk) + t] * c) + (h * dim) + d];
                    }

                    expected[(i * c) + (h * dim) + d] = (float)(acc / sum);
                }
            }
        }

        Kit.AssertClose(expected, y, 1e-5, 1e-4, $"{height}x{width} k{kernel} d{dilation}");
    }

    [Fact]
    public void RejectsAGridSmallerThanTheDilatedKernel()
    {
        var tg = new TestGraph();
        var q = tg.InF("q", 6 * 6, 4);
        var rpb = tg.InF("rpb", 1, 5, 5);
        Assert.Throws<ArgumentException>(() => tg.B.Emit1("NeighborhoodAttention2D", [q, q, q, rpb], Attributes.From(("height", 6L), ("width", 6L),
            ("kernel", 3L), ("dilation", 3L), ("heads", 1L))));
    }
}
