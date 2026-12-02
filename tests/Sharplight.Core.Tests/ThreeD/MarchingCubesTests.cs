using System.Numerics;
using Sharplight.ThreeD;
using Sharplight.Vision;
using Xunit;

namespace Sharplight.Core.Tests.ThreeD;

/// <summary>Marching cubes (closed, outward-wound surfaces at the right place), the triplane sampler (PyTorch's grid_sample) and TripoSR's image framing.</summary>
public sealed class MarchingCubesTests
{
    private static float[] Sphere(int n, float radius, Vector3 center)
    {
        var field = new float[n * n * n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                for (int k = 0; k < n; k++)
                {
                    field[(((i * n) + j) * n) + k] = radius - Vector3.Distance(new Vector3(i, j, k), center);
                }
            }
        }

        return field;
    }

    [Fact]
    public void Sphere_IsClosed_OnTheSurface_AndWoundOutward()
    {
        const int N = 24;
        var center = new Vector3(11.3f, 12.1f, 10.7f);
        var (positions, indices) = MarchingCubes.Extract(Sphere(N, 7.5f, center), N, N, N, 0f);
        var mesh = new Mesh3D(positions, indices);
        Assert.True(mesh.TriangleCount > 500);
        for (int v = 0; v < mesh.VertexCount; v++)
        {
            Assert.InRange(Vector3.Distance(mesh.Position(v), center), 7.3f, 7.6f);
        }

        // Every edge is shared by exactly two triangles, once in each direction (a closed, consistently wound surface).
        var directed = new HashSet<(int, int)>();
        for (int t = 0; t < indices.Length; t += 3)
        {
            for (int e = 0; e < 3; e++)
            {
                Assert.True(directed.Add((indices[t + e], indices[t + ((e + 1) % 3)])));
            }
        }

        Assert.All(directed, d => Assert.Contains((d.Item2, d.Item1), directed));

        // Counter-clockwise from outside: the face normals point away from the centre.
        int outward = 0;
        for (int t = 0; t < indices.Length; t += 3)
        {
            var a = mesh.Position(indices[t]);
            var normal = Vector3.Cross(mesh.Position(indices[t + 1]) - a, mesh.Position(indices[t + 2]) - a);
            outward += Vector3.Dot(normal, a - center) > 0 ? 1 : 0;
        }

        Assert.Equal(mesh.TriangleCount, outward);
    }

    [Fact]
    public void FieldAboveEverywhere_GivesNoSurface()
    {
        var field = Enumerable.Repeat(1f, 27).ToArray();
        var (positions, indices) = MarchingCubes.Extract(field, 3, 3, 3, 0f);
        Assert.Empty(positions);
        Assert.Empty(indices);
        Assert.Throws<ArgumentException>(() => MarchingCubes.Extract(field, 3, 3, 2, 0f));
    }

    [Fact]
    public void Sampler_MatchesGridSampleConventions()
    {
        // One 2x2 plane per axis pair, one channel: values 1, 2 (top row), 3, 4.
        float[] planes = [1, 2, 3, 4, 10, 20, 30, 40, 100, 200, 300, 400];
        Span<float> f = stackalloc float[3];
        // Pixel centres sit at -0.5 and 0.5 in normalized coordinates (align_corners=False).
        TriplaneSampler.Sample(planes, 1, 2, 2, -0.5f, -0.5f, 0.5f, f);
        Assert.Equal(1f, f[0], 1e-6f);    // xy at (u=-0.5, v=-0.5): top-left
        Assert.Equal(30f, f[1], 1e-5f);   // xz at (u=-0.5, v=0.5): bottom-left
        Assert.Equal(300f, f[2], 1e-4f);  // yz at (u=-0.5, v=0.5)
        // The border falls off to zero padding: at u = -1 half of the left column remains.
        TriplaneSampler.Sample(planes, 1, 2, 2, -1f, -0.5f, 0f, f);
        Assert.Equal(0.5f, f[0], 1e-6f);
        var lattice = TriplaneSampler.Lattice(planes, 0, 1, 2, 2, [-0.5f, 0.5f]);
        Assert.Equal([1f, 3f, 2f, 4f], lattice);   // [u index, v index]
        var grid = TriplaneSampler.GridCoordinates(5, 0.87f);
        Assert.Equal(-1f, grid[0], 1e-6f);
        Assert.Equal(0f, grid[2], 1e-6f);
        Assert.Equal(1f, grid[4], 1e-6f);
    }

    [Fact]
    public void Preparation_FramesTheForegroundOnGray()
    {
        // A 40x20 white image with a 10x6 red block.
        const int W = 40;
        const int H = 20;
        var rgb = Enumerable.Repeat((byte)255, 3 * W * H).ToArray();
        for (int y = 5; y < 11; y++)
        {
            for (int x = 20; x < 30; x++)
            {
                int p = 3 * ((y * W) + x);
                rgb[p + 1] = 0;
                rgb[p + 2] = 0;
            }
        }

        var image = new ImageInput(W, H, rgb);
        var mask = TriplaneImagePreparation.ForegroundMask(image)!;
        Assert.Equal(60, mask.Count(m => m));
        var framed = TriplaneImagePreparation.Prepare(image, null, removeBackground: true, ratio: 0.5f);
        // numpy's crop drops the last row and column: 9 x 5, padded to 9 x 9, then to int(9 / 0.5) = 18.
        Assert.Equal(18, framed.Width);
        Assert.Equal(18, framed.Height);
        Assert.Equal(127, framed.Rgb.Span[0]);
        int centre = 3 * ((9 * 18) + 9);
        Assert.Equal([255, 0, 0], framed.Rgb.Span.Slice(centre, 3).ToArray());
        Assert.Same(image, TriplaneImagePreparation.Prepare(image, null, removeBackground: false, ratio: 0.85f));
        var patches = TriplaneImagePreparation.Patches(framed, 32, 16);
        Assert.Equal(4 * 3 * 16 * 16, patches.Length);
    }

    [Fact]
    public void Preparation_WithAnAlphaMatte_BlendsOnGrayLikeRunPy()
    {
        // numpy float32: (rgb / 255 * a + (1 - a) * 0.5) * 255, truncated, for every 8-bit value and alpha: sum 8323308.
        long sum = 0;
        for (int v = 0; v < 256; v++)
        {
            for (int a = 0; a < 256; a++)
            {
                sum += TriplaneImagePreparation.Blend((byte)v, a / 255f);
            }
        }

        Assert.Equal(8323308, sum);

        // A photo-like image (no common border colour, so the heuristic gives up) with a matte: a soft 3-pixel row inside a 6x4 image.
        const int W = 6;
        const int H = 4;
        var rgb = new byte[3 * W * H];
        for (int i = 0; i < rgb.Length; i++)
        {
            rgb[i] = (byte)((i * 37) % 251);
        }

        byte[] colours = [200, 10, 77, 255, 0, 30, 13, 250, 99];
        colours.CopyTo(rgb, 3 * ((1 * W) + 1));
        var alpha = new byte[W * H];
        alpha[(1 * W) + 1] = 128;
        alpha[(1 * W) + 2] = 1;
        alpha[(1 * W) + 3] = 254;
        alpha[(2 * W) + 4] = 255;   // widens the box: rows 1..2, columns 1..4 → numpy's crop keeps 1 row, 3 columns
        var image = new ImageInput(W, H, rgb);
        Assert.Null(TriplaneImagePreparation.ForegroundMask(image));
        Assert.Same(image, TriplaneImagePreparation.Prepare(image, null, removeBackground: true, ratio: 1f));
        Assert.Same(image, TriplaneImagePreparation.Prepare(image, alpha, removeBackground: false, ratio: 1f));
        Assert.Same(image, TriplaneImagePreparation.Prepare(image, new byte[W * H], removeBackground: true, ratio: 1f));
        Assert.Throws<ArgumentException>(() => TriplaneImagePreparation.Prepare(image, new byte[3], removeBackground: true, ratio: 1f));

        var framed = TriplaneImagePreparation.Prepare(image, alpha, removeBackground: true, ratio: 1f);
        Assert.Equal((3, 3), (framed.Width, framed.Height));
        // The crop's row sits in the middle row of the 3x3 square; the reference values come from run.py's arithmetic in numpy.
        Assert.Equal([163, 68, 102, 128, 127, 127, 13, 249, 99], framed.Rgb.Span.Slice(9, 9).ToArray());
        Assert.All(framed.Rgb.Span.Slice(0, 9).ToArray(), value => Assert.Equal(127, value));
    }
}
