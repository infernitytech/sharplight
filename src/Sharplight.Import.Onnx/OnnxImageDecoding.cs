using Sharplight.ImageCodecs;
using Sharplight.Runtime;

namespace Sharplight.Import.Onnx;

/// <summary>
/// Plugs the decoders of <c>Sharplight.ImageCodecs</c> into the IR <c>ImageDecode</c> op (<see cref="ImageDecodeKernel"/>), so the CPU
/// provider runs ONNX <c>ImageDecoder</c> nodes of runtime bytes without depending on the codecs itself (#933). The importer registers them
/// when it emits the op and <c>AddOnnxImporter()</c> does too; call <see cref="Register"/> when running such a graph without either.
/// </summary>
public static class OnnxImageDecoding
{
    /// <summary>Makes <see cref="ImageCodec"/> the <see cref="ImageDecodeKernel.Decoder"/> unless a decoder is registered already. Idempotent.</summary>
    public static void Register() => ImageDecodeKernel.Decoder ??= Decode;

    /// <summary>Decodes with <see cref="ImageCodec"/>; an image over <paramref name="maxPixels"/> fails on its header.</summary>
    internal static ImageDecodeResult Decode(ReadOnlySpan<byte> encoded, string pixelFormat, long maxPixels)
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
            return new ImageDecodeResult(image.Width, image.Height, image.Channels, image.Pixels);
        }
        catch (ImageTooLargeException exception)
        {
            throw new InvalidOperationException(
                $"ImageDecode: the image is {exception.Height}x{exception.Width} (height x width), more than the compiled bound of {maxPixels} pixels",
                exception);
        }
    }
}
