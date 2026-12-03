using Sharplight.ThreeD;
using Sharplight.Vision;
using Xunit;

namespace Sharplight.Core.Tests.ThreeD;

/// <summary>The host side of Hunyuan3D: noise schedules, the coarse-to-fine volume, image framing.</summary>
public class ShapeDiffusionTests
{
    [Fact]
    public void EulerSchedule_IsTheAuthorsLinspace_EndingInAnEmptyStep()
    {
        var sigmas = new ShapeSchedule(ShapeDiffusionGraphs.EulerSchedule, 1000, 1f, 50).Sigmas(5);
        Assert.Equal([0f, 0.25f, 0.5f, 0.75f, 1f, 1f], sigmas);
        Assert.Equal([0f, 1f], new ShapeSchedule(ShapeDiffusionGraphs.EulerSchedule, 1000, 1f, 50).Sigmas(1));
    }

    [Fact]
    public void ConsistencySchedule_PicksDistilledTimesteps()
    {
        // pcm_timesteps 100: timesteps 0, 9, 19, ..., 989 of linspace(0, 1, 1000); five steps take every twentieth.
        var sigmas = new ShapeSchedule(ShapeDiffusionGraphs.ConsistencySchedule, 1000, 1f, 100).Sigmas(5);
        float[] expected = [0f, 199f / 999f, 399f / 999f, 599f / 999f, 799f / 999f, 1f];
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], sigmas[i], 1e-6f);
        }
    }

    [Theory]
    [InlineData(40)]
    [InlineData(128)]
    [InlineData(254)]
    public void CoarseToFine_GivesTheDenseSurface(int resolution)
    {
        // A saturated occupancy logit of a sphere with a spherical cavity.
        int evaluated = 0;
        void Query(float[] points, float[] results, int count)
        {
            evaluated += count;
            for (int i = 0; i < count; i++)
            {
                float r = MathF.Sqrt((points[3 * i] * points[3 * i]) + (points[(3 * i) + 1] * points[(3 * i) + 1]) + (points[(3 * i) + 2] * points[(3 * i) + 2]));
                results[i] = Math.Clamp((0.2f - MathF.Abs(r - 0.6f)) * 100f, -5f, 5f);
            }
        }

        var dense = ShapeVolume.Sample(resolution, 1.01f, 4096, Query, dense: true, cancellationToken: TestContext.Current.CancellationToken);
        int all = evaluated;
        evaluated = 0;
        var refined = ShapeVolume.Sample(resolution, 1.01f, 4096, Query, cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal((long)(resolution + 1) * (resolution + 1) * (resolution + 1), all);
        if (ShapeVolume.Levels(resolution).Count > 1)
        {
            Assert.True(evaluated < all, $"{evaluated} of {all} points");
        }

        int side = resolution + 1;
        var (a, ai) = MarchingCubes.Extract(dense, side, side, side, 0f);
        var (b, bi) = MarchingCubes.Extract(refined, side, side, side, 0f);
        Assert.Equal(a, b);
        Assert.Equal(ai, bi);
    }

    [Fact]
    public void Framing_CentresTheObjectOnWhite()
    {
        // A 20x10 red object in a 100x60 image: scaled to 85 px wide on a 100x100 white square.
        var rgb = new byte[3 * 100 * 60];
        var alpha = new byte[100 * 60];
        for (int y = 30; y < 40; y++)
        {
            for (int x = 10; x < 30; x++)
            {
                rgb[3 * ((y * 100) + x)] = 200;
                alpha[(y * 100) + x] = 255;
            }
        }

        var framed = ShapeImagePreparation.Frame(new RgbImage(100, 60, rgb), alpha, 0.85f);
        Assert.Equal((100, 100), (framed.Width, framed.Height));
        (byte, byte, byte) At(int x, int y) => (framed.Rgb.Span[3 * ((y * 100) + x)], framed.Rgb.Span[(3 * ((y * 100) + x)) + 1], framed.Rgb.Span[(3 * ((y * 100) + x)) + 2]);
        Assert.Equal(((byte)255, (byte)255, (byte)255), At(50, 20));
        Assert.Equal(((byte)255, (byte)255, (byte)255), At(5, 50));
        Assert.Equal(((byte)200, (byte)0, (byte)0), At(50, 50));
        Assert.Equal(((byte)200, (byte)0, (byte)0), At(8, 50));
    }
}
