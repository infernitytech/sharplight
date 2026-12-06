using System.Security.Cryptography;
using Sharplight.Imaging;

namespace Sharplight.Vision.Tests;

/// <summary>
/// The 8-bit resize against torchvision 0.23's <c>resize(uint8 tensor, antialias=True)</c> bit for bit (#1846): int16 coefficients with a per-axis
/// fraction-bit count, integer sums, the horizontal pass first (<see cref="ImageResizeReference.Torchvision"/>). Hashes from
/// tools/torchvision_resize_hashes.py; sources as in <see cref="PillowResizeTests"/>.
/// </summary>
public class TorchvisionResizeTests
{
    [Theory]
    [InlineData("shapes", 317, 211, 224, 224, ImageResampleFilter.Bicubic, "784b211e90df913f5f1cc4975bf92753ed698b114cb8d2c20448a2f94452acb4")]
    [InlineData("shapes", 317, 211, 300, 50, ImageResampleFilter.Bilinear, "14f6a0abf25e25957b59f74e98213ce522bf163f629e7ad6533109fc0222ee91")]
    [InlineData("shapes", 317, 211, 317, 97, ImageResampleFilter.Bicubic, "5d05e9d4803956e944760d28a283445250ec1376316a3c9b8b97dafc6b8840cf")]
    [InlineData("shapes", 317, 211, 512, 389, ImageResampleFilter.Bilinear, "e02bc4dc164067034cfd621f56fae14d4cf13479f6d68bd0546bd7bede59b94d")]
    [InlineData("shapes", 317, 211, 448, 211, ImageResampleFilter.Bicubic, "e6f4c483a3c26256c19683afd7e4e769c00069269255fbc55010851e31a5f59f")]
    [InlineData("synthetic", 640, 480, 224, 224, ImageResampleFilter.Bicubic, "ef8138dd7de2bbf418f01cba0e2c63c22eead8b594179986290a5bb6f01d8174")]
    [InlineData("synthetic", 640, 480, 213, 480, ImageResampleFilter.Bilinear, "78cb7007d390c34e6ca8e8a5b1c1cc1914110895a09cb64ec6d728466f80769e")]
    [InlineData("synthetic", 97, 61, 251, 173, ImageResampleFilter.Bicubic, "4f08445103238f899f721872d802e799aef005f51b27dd4fa26bd847a1899f9a")]
    [InlineData("synthetic", 97, 61, 33, 19, ImageResampleFilter.Bilinear, "12e72ac6b44c0369faa453c795d7ab9e0c15e5c5b4c3eecbb7d3b21875bc3447")]
    [InlineData("synthetic", 97, 61, 45, 200, ImageResampleFilter.Bicubic, "d06566cffce1ad3116782e32b217fc8487ab6a6261e1d655f8f10dace4f6d202")]
    [InlineData("synthetic", 1280, 720, 588, 336, ImageResampleFilter.Bicubic, "de4d6a17ad07f737489f13e5f87aef21ef84620d1932cf8214adc56b6b61cb4d")]
    public void Resize_MatchesTorchvisionBitForBit(string kind, int w, int h, int dw, int dh, ImageResampleFilter filter, string sha256)
    {
        var src = kind == "shapes" ? PillowResizeTests.ShapesCrop(w, h) : PillowResizeTests.Synthetic(w, h);
        var ours = VisionPreprocessor.Resize(src, w, h, dw, dh, filter, ImageResizeReference.Torchvision);
        Assert.Equal(sha256, Convert.ToHexStringLower(SHA256.HashData(ours)));

        var config = new ImageProcessorConfig
        {
            ResizeMode = ImageResizeMode.Exact, Width = dw, Height = dh, Filter = filter, ResizeReference = ImageResizeReference.Torchvision,
        };
        PillowResizeTests.AssertProcessorMatches(config, src, w, h, ours);
    }

    [Fact]
    public void Int16Coefficients_PickTheLargestPrecisionThatFitsInt16()
    {
        foreach (var (inSize, outSize, filter) in new[] { (640, 224, ImageResampleFilter.Bicubic), (97, 251, ImageResampleFilter.Bilinear), (211, 7, ImageResampleFilter.Bicubic) })
        {
            var (start, count, w, max, precision) = ImageResampling.Int16Coefficients(inSize, outSize, filter);
            var (start64, count64, _, max64) = ImageResampling.Coefficients64(inSize, outSize, filter);
            Assert.Equal(start64, start);
            Assert.Equal(count64, count);
            Assert.Equal(max64, max);
            Assert.InRange(precision, 1, 21);
            Assert.All(w, v => Assert.InRange(v, short.MinValue, short.MaxValue));
            // The largest tap would leave int16 at one more fraction bit.
            Assert.True(w.Max() * 2 + 2 >= 1 << 15 || precision == 21, $"{inSize}->{outSize}: precision {precision}, largest tap {w.Max()}");
        }
    }

    [Fact]
    public void ProcessorConfig_RoundTripsTheResizeReference()
    {
        foreach (var reference in Enum.GetValues<ImageResizeReference>())
        {
            var config = new ImageProcessorConfig { ResizeReference = reference };
            using var document = System.Text.Json.JsonDocument.Parse(config.ToJson().ToJsonString());
            Assert.Equal(reference, ImageProcessorConfig.FromJson(document.RootElement).ResizeReference);
        }

        using var empty = System.Text.Json.JsonDocument.Parse("{}");
        Assert.Equal(ImageResizeReference.Pillow, ImageProcessorConfig.FromJson(empty.RootElement).ResizeReference);
    }
}
