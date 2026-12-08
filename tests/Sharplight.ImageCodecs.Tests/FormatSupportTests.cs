using System.Text;

namespace Sharplight.ImageCodecs.Tests;

/// <summary>
/// What decoding through Skia (#2296) refuses: formats Skia has no codec for fail with <see cref="NotSupportedException"/> naming the format,
/// broken files of a known format with <see cref="InvalidDataException"/>.
/// </summary>
public sealed class FormatSupportTests
{
    public static TheoryData<string, byte[]> Unsupported => new()
    {
        { "JPEG 2000", [0x00, 0x00, 0x00, 0x0C, 0x6A, 0x50, 0x20, 0x20, 0x0D, 0x0A, 0x87, 0x0A, 0, 0, 0, 0] },
        { "TIFF", [(byte)'I', (byte)'I', 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00] },
        { "Netpbm", Encoding.ASCII.GetBytes("P6\n1 1\n255\n\x01\x02\x03") },
        { "HEIF/AVIF", [0x00, 0x00, 0x00, 0x18, (byte)'f', (byte)'t', (byte)'y', (byte)'p', (byte)'h', (byte)'e', (byte)'i', (byte)'c', 0, 0, 0, 0] },
    };

    [Theory]
    [MemberData(nameof(Unsupported))]
    public void UnsupportedFormat_IsNamedInTheError(string name, byte[] file)
    {
        var error = Assert.Throws<NotSupportedException>(() => ImageCodec.DecodeSamples(file, ImagePixelFormat.Rgb));
        Assert.Contains(name, error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void UnknownBytes_AreNotSupported()
    {
        Assert.Throws<NotSupportedException>(() => ImageCodec.Decode("not an image at all"u8));
    }

    [Fact]
    public void EmptyData_IsInvalid()
    {
        Assert.Throws<InvalidDataException>(() => ImageCodec.Decode([]));
    }

    [Fact]
    public void TruncatedJpeg_IsInvalid()
    {
        string folder = Path.Combine(AppContext.BaseDirectory, "Fixtures", "jpeg");
        byte[] data = File.ReadAllBytes(Path.Combine(folder, "baseline-420-131x77.jpg"));
        Assert.Throws<InvalidDataException>(() => ImageCodec.Decode(data.AsSpan(0, data.Length / 2)));
    }

    [Fact]
    public void GrayJpeg_DecodesToOneChannel_AndReplicatesItForRgb()
    {
        byte[] data = File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "Fixtures", "jpeg", "gray-64x48.jpg"));
        var gray = ImageCodec.DecodeSamples(data);
        Assert.Equal(1, gray.Channels);
        using var rgb = ImageCodec.Decode(data);
        var samples = gray.Pixels.Span;
        var pixels = rgb.Rgb.Span;
        for (int p = 0; p < samples.Length; p++)
        {
            Assert.Equal(samples[p], pixels[3 * p]);
            Assert.Equal(samples[p], pixels[(3 * p) + 1]);
            Assert.Equal(samples[p], pixels[(3 * p) + 2]);
        }
    }

    [Fact]
    public void WebPWithAlpha_ReturnsItsAlphaPlane()
    {
        byte[] data = File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "Fixtures", "webp", "lossless-alpha-23x19.webp"));
        using var image = ImageCodec.Decode(data, out byte[]? alpha);
        Assert.NotNull(alpha);
        Assert.Equal(image.Width * image.Height, alpha.Length);
        Assert.Contains(alpha, a => a == 0);
    }
}
