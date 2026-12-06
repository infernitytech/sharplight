using System.Security.Cryptography;
using Sharplight.Imaging;

namespace Sharplight.Vision.Tests;

/// <summary>
/// The 8-bit resize against Pillow 13's <c>Image.resize</c> bit for bit (#1808): fixed-point coefficients, integer sums, Pillow's pass order
/// (<see cref="ImageResizeReference.Pillow"/>).
/// Hashes from tools/pillow_resize_hashes.py.
/// </summary>
public class PillowResizeTests
{
    [Theory]
    [InlineData("shapes", 317, 211, 224, 224, ImageResampleFilter.Bicubic, "93683276d69621c40f17aa05ce60c4758c49feb3c1f92f92830ebbb744cdeb98")]
    [InlineData("shapes", 317, 211, 300, 50, ImageResampleFilter.Bilinear, "d0d78db798483ea421a00e7dd9cb2d9ac5c968f2ea654fb34a360163b9ba654e")]
    [InlineData("shapes", 317, 211, 317, 97, ImageResampleFilter.Bicubic, "0492344a75d52811836409fc53af8e3815ba24c9a701e1bd6186af37455f0421")]
    [InlineData("shapes", 317, 211, 640, 7, ImageResampleFilter.Lanczos, "2330b15447b831f8320566ece847c968b8bce6965ecca65c9b0deeaed5b58dc1")]
    [InlineData("shapes", 317, 211, 512, 389, ImageResampleFilter.Bilinear, "006ed87604eab567f61710263c73d405062c3f905303f9102db2248ae22d4a27")]
    [InlineData("synthetic", 640, 480, 224, 224, ImageResampleFilter.Bicubic, "ea45890a58056752b1be51159aa67e96fc5350ce3c96437ced7e5a49dc1d9fe2")]
    [InlineData("synthetic", 640, 480, 213, 480, ImageResampleFilter.Bilinear, "042d1243f758f72d1a2b5d09e2bfd5e13f44dea68b555a87b3ad58e664964ed9")]
    [InlineData("synthetic", 97, 61, 251, 173, ImageResampleFilter.Lanczos, "f71d84c1a06b8693ebdd71c3c05f8d757e300ab084d799d26b15b7b754154927")]
    [InlineData("synthetic", 97, 61, 33, 19, ImageResampleFilter.Lanczos, "742c83fbb411f68dae5042a85c4fc6cab69e7582785acd1eead03513e135374e")]
    [InlineData("synthetic", 97, 61, 45, 200, ImageResampleFilter.Bicubic, "7b504f18dd16f16b7914c2f762b948a1431e70e0aa404b40468f6b8f5ef9fb53")]
    public void Resize_MatchesPillowBitForBit(string kind, int w, int h, int dw, int dh, ImageResampleFilter filter, string sha256)
    {
        var src = kind == "shapes" ? ShapesCrop(w, h) : Synthetic(w, h);
        var ours = VisionPreprocessor.Resize(src, w, h, dw, dh, filter, ImageResizeReference.Pillow);
        Assert.Equal(sha256, Convert.ToHexStringLower(SHA256.HashData(ours)));

        // The same through ImageProcessor, whose default reference is Pillow 11+ (#1846; before, it always ran the horizontal pass first).
        AssertProcessorMatches(new ImageProcessorConfig { ResizeMode = ImageResizeMode.Exact, Width = dw, Height = dh, Filter = filter }, src, w, h, ours);
    }

    /// <summary>Asserts that <paramref name="config"/>'s processor turns <paramref name="src"/> into <paramref name="expected"/> / 255 (planar).</summary>
    internal static void AssertProcessorMatches(ImageProcessorConfig config, byte[] src, int w, int h, byte[] expected)
    {
        using var processed = new ImageProcessor(config).Process(new RgbImage(w, h, src));
        var planes = processed.Planes.Span;
        int pixels = config.Width * config.Height;
        for (int i = 0; i < pixels; i++)
        {
            for (int c = 0; c < 3; c++)
            {
                Assert.Equal(expected[i * 3 + c] * (1f / 255f), planes[c * pixels + i]);
            }
        }
    }

    [Fact]
    public void FixedCoefficients_AreRoundedFromTheNormalizedDoubles()
    {
        var (start, count, w, max) = ImageResampling.Coefficients64(640, 224, ImageResampleFilter.Bicubic);
        var (fs, fc, fw, fm) = ImageResampling.FixedCoefficients(640, 224, ImageResampleFilter.Bicubic);
        Assert.Equal(start, fs);
        Assert.Equal(count, fc);
        Assert.Equal(max, fm);
        for (int o = 0; o < 224; o++)
        {
            double sum = 0;
            for (int i = 0; i < count[o]; i++)
            {
                sum += w[o * max + i];
                Assert.Equal(Math.Round(w[o * max + i] * (1 << 22), MidpointRounding.AwayFromZero), fw[o * max + i]);
            }

            Assert.Equal(1.0, sum, 12);
        }
    }

    internal static byte[] ShapesCrop(int w, int h)
    {
        var shapes = Env.Shapes();
        var rgb = shapes.Rgb.Span;
        var crop = new byte[w * h * 3];
        for (int y = 0; y < h; y++)
        {
            rgb.Slice(y * shapes.Width * 3, w * 3).CopyTo(crop.AsSpan(y * w * 3));
        }

        return crop;
    }

    /// <summary>A gradient with wrap-around edges and hashed noise in the low bits (mirrored in tools/pillow_resize_hashes.py).</summary>
    internal static byte[] Synthetic(int w, int h)
    {
        var rgb = new byte[w * h * 3];
        for (uint y = 0; y < h; y++)
        {
            for (uint x = 0; x < w; x++)
            {
                for (uint c = 0; c < 3; c++)
                {
                    uint hashed = (x * 73856093u) ^ (y * 19349663u) ^ (c * 83492791u);
                    rgb[(y * w + x) * 3 + c] = (byte)((x * 2 + y * 3 + c * 40 + (hashed >> 27)) & 255);
                }
            }
        }

        return rgb;
    }
}
