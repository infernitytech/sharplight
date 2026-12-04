using Sharplight.Imaging;
using Sharplight.Vision;

namespace Sharplight.ImageCodecs.Tests;

/// <summary>
/// The public decode API (#1085): <see cref="ImageCodec.Decode(ReadOnlySpan{byte}, long)"/> returns the <see cref="RgbImage"/> the vision tasks take, for
/// every format, and <see cref="ImageCodec.Decode(ReadOnlySpan{byte}, out byte[], long)"/> the transparency plane besides.
/// </summary>
public sealed class RgbImageDecodeTests
{
    [Fact]
    public void Png_DecodesToTheEncodedRgb()
    {
        var image = Gradient(5, 3);
        var decoded = ImageCodec.Decode(PngCodec.Encode(image).ToArray());
        Assert.Equal((5, 3), (decoded.Width, decoded.Height));
        Assert.Equal(image.Rgb.ToArray(), decoded.Rgb.ToArray());
    }

    [Fact]
    public void RgbaPng_ReturnsItsAlphaPlane_AndNoPlaneWhenOpaque()
    {
        var image = Gradient(4, 2);
        byte[] alpha = [255, 255, 255, 255, 0, 64, 128, 255];
        var decoded = ImageCodec.Decode(PngCodec.EncodeRgba(image, alpha).ToArray(), out byte[]? plane);
        Assert.Equal(image.Rgb.ToArray(), decoded.Rgb.ToArray());
        Assert.Equal(alpha, plane);

        ImageCodec.Decode(PngCodec.EncodeRgba(image, [.. Enumerable.Repeat((byte)255, 8)]).ToArray(), out byte[]? opaque);
        Assert.Null(opaque);
    }

    [Fact]
    public void OwnDecoderFormat_DecodesToTheRgbSamples()
    {
        string folder = Path.Combine(AppContext.BaseDirectory, "Fixtures", "webp");
        Assert.SkipUnless(Directory.Exists(folder), "no WebP fixtures");
        string path = Directory.GetFiles(folder, "*.webp").Order(StringComparer.Ordinal).First();
        byte[] data = File.ReadAllBytes(path);
        var samples = ImageCodec.DecodeSamples(data, ImagePixelFormat.Rgb);
        var image = ImageCodec.Decode(data, out byte[]? alpha);
        Assert.Null(alpha);
        Assert.Equal((samples.Width, samples.Height), (image.Width, image.Height));
        Assert.Equal(samples.Pixels.ToArray(), image.Rgb.ToArray());
        Assert.Equal(image.Rgb.ToArray(), ImageCodec.Read(path).Rgb.ToArray());
    }

    private static RgbImage Gradient(int width, int height)
    {
        var rgb = new byte[3 * width * height];
        for (int i = 0; i < rgb.Length; i++)
        {
            rgb[i] = (byte)(i * 7);
        }

        return new RgbImage(width, height, rgb);
    }
}
