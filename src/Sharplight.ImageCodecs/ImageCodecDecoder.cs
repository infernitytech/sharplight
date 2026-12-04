using Sharplight.Runtime;

namespace Sharplight.ImageCodecs;

/// <summary>
/// The <see cref="IImageDecoder"/> over <see cref="ImageCodec"/> (JPEG, JPEG 2000, WebP, Netpbm, TIFF bit-exact with Pillow; PNG, BMP, GIF, PSD,
/// TGA through StbImageSharp): what <c>services.AddImageCodecs()</c> registers, so the hosts decode image inputs (chat image parts, visual document
/// embeddings) and the CPU provider runs the IR <c>ImageDecode</c> op without depending on the codecs themselves (#933, #1055). Stateless and thread safe.
/// </summary>
public sealed class ImageCodecDecoder : IImageDecoder
{
    /// <inheritdoc />
    /// <exception cref="NotSupportedException">The format is not supported, or <paramref name="pixelFormat"/> is not <c>rgb</c>, <c>bgr</c> or <c>grayscale</c>.</exception>
    /// <exception cref="ImageTooLargeException">The image header declares more than <paramref name="maxPixels"/> pixels.</exception>
    /// <exception cref="InvalidDataException">The data is malformed.</exception>
    public ImageDecodeResult Decode(ReadOnlySpan<byte> encoded, string pixelFormat, long maxPixels)
    {
        var format = pixelFormat switch
        {
            "rgb" => ImagePixelFormat.Rgb,
            "bgr" => ImagePixelFormat.Bgr,
            "grayscale" => ImagePixelFormat.Grayscale,
            _ => throw new NotSupportedException($"Image pixel format '{pixelFormat}' (rgb, bgr or grayscale)."),
        };
        var image = ImageCodec.DecodeSamples(encoded, format, maxPixels);
        return new ImageDecodeResult(image.Width, image.Height, image.Channels, image.TakePixels());
    }
}
