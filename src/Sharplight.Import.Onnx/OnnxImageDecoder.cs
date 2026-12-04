using Sharplight.ImageCodecs;
using Sharplight.Runtime;

namespace Sharplight.Import.Onnx;

/// <summary>
/// The <see cref="IImageDecoder"/> of the IR <c>ImageDecode</c> op over the decoders of <c>Sharplight.ImageCodecs</c> (JPEG, JPEG 2000, WebP,
/// Netpbm, TIFF bit-exact with Pillow; PNG, BMP, GIF, PSD, TGA through StbImageSharp), so the CPU provider runs ONNX <c>ImageDecoder</c>
/// nodes of runtime bytes without depending on the codecs itself (#933). <c>AddOnnxImporter()</c> registers it and <c>AddCpuProvider()</c>
/// passes it to the provider; without the container, pass an instance to the <c>CpuProvider</c> constructor. Stateless and thread safe.
/// </summary>
public sealed class OnnxImageDecoder : IImageDecoder
{
    /// <inheritdoc />
    /// <exception cref="NotSupportedException"><paramref name="pixelFormat"/> is not <c>rgb</c>, <c>bgr</c> or <c>grayscale</c>.</exception>
    /// <exception cref="InvalidOperationException">The image header declares more than <paramref name="maxPixels"/> pixels.</exception>
    public ImageDecodeResult Decode(ReadOnlySpan<byte> encoded, string pixelFormat, long maxPixels)
    {
        var format = pixelFormat switch
        {
            "rgb" => ImagePixelFormat.Rgb,
            "bgr" => ImagePixelFormat.Bgr,
            "grayscale" => ImagePixelFormat.Grayscale,
            _ => throw new NotSupportedException($"ImageDecode pixel_format {pixelFormat}"),
        };
        try
        {
            var image = ImageCodec.DecodeSamples(encoded, format, maxPixels);
            return new ImageDecodeResult(image.Width, image.Height, image.Channels, image.TakePixels());
        }
        catch (ImageTooLargeException exception)
        {
            throw new InvalidOperationException(
                $"ImageDecode: the image is {exception.Height}x{exception.Width} (height x width), more than the compiled bound of {maxPixels} pixels",
                exception);
        }
    }
}
