using Microsoft.Extensions.DependencyInjection;
using Sharplight.Imaging;
using Sharplight.Runtime;
using Sharplight.Vision;

namespace Sharplight.ImageCodecs.Tests;

/// <summary>#1055: <see cref="ImageCodecDecoder"/> is the engine's <see cref="IImageDecoder"/>, registered by <c>services.AddImageCodecs()</c>.</summary>
public sealed class ImageCodecDecoderTests
{
    [Fact]
    public void AddImageCodecsRegistersTheDecoderOnce_AndKeepsAnotherOne()
    {
        var services = new ServiceCollection().AddImageCodecs().AddImageCodecs();
        var descriptor = Assert.Single(services, d => d.ServiceType == typeof(IImageDecoder));
        Assert.Equal(typeof(ImageCodecDecoder), descriptor.ImplementationType);

        var other = new ServiceCollection().AddSingleton<IImageDecoder>(new ImageCodecDecoder()).AddImageCodecs();
        Assert.Null(Assert.Single(other, d => d.ServiceType == typeof(IImageDecoder)).ImplementationType);
    }

    [Fact]
    public void DecodeRgbMatchesImageCodec_AndHonorsTheLimit()
    {
        var gray = new RgbImage(3, 2, Enumerable.Range(0, 6).SelectMany(i => new[] { (byte)(i * 40), (byte)(i * 40), (byte)(i * 40) }).ToArray());
        byte[] png = PngCodec.Encode(gray).ToArray();
        var decoded = new ImageCodecDecoder().DecodeRgb(png);
        Assert.Equal(ImageCodec.Decode(png).Rgb.ToArray(), decoded.Rgb.ToArray());
        Assert.Equal((3, 2), (decoded.Width, decoded.Height));
        Assert.Throws<ImageTooLargeException>(() => new ImageCodecDecoder().DecodeRgb(png, maxPixels: 5));
        Assert.Throws<NotSupportedException>(() => new ImageCodecDecoder().Decode(png, "rgba", long.MaxValue));
    }
}
