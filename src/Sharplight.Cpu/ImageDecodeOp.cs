using Sharplight.ImageCodecs;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// Decodes an encoded image file (i32 byte values) to i32 HWC pixels with <see cref="ImageCodec"/> (see <c>StandardOps.ImageDecode</c>).
/// With <paramref name="countSymbol"/> the output is <c>[height · width, channels]</c> sized for its bound, and the op publishes the pixel
/// count, height and width; otherwise the output is a fixed <c>[height, width, channels]</c> and another image size fails.
/// </summary>
internal sealed unsafe class ImageDecodeOp(TRef x, TRef y, ImagePixelFormat format, string? countSymbol, string? heightSymbol, string? widthSymbol)
    : CpuOp
{
    public override string Name => "ImageDecode";

    public override void Run(RunParameters p)
    {
        long length = x.Elements(p);
        var encoded = new byte[length];
        int* source = (int*)x.P;
        for (long i = 0; i < length; i++)
        {
            encoded[i] = unchecked((byte)source[i]);
        }

        // The compiled bound is checked on the header, before the decoder allocates (hostile headers declaring huge sizes fail fast).
        long maxPixels = countSymbol is null ? y.Dims[0] * y.Dims[1] : y.Dims[0];
        DecodedImage image;
        try
        {
            image = ImageCodec.Decode(encoded, format, maxPixels);
        }
        catch (ImageTooLargeException exception)
        {
            throw new InvalidOperationException(
                $"ImageDecode: the image is {exception.Height}x{exception.Width} (height x width), more than the compiled bound of {maxPixels} pixels",
                exception);
        }

        long pixels = (long)image.Width * image.Height;
        if (countSymbol is null)
        {
            if (image.Height != y.Dims[0] || image.Width != y.Dims[1])
            {
                throw new InvalidOperationException(
                    $"ImageDecode: the image is {image.Height}x{image.Width} (height x width), the compiled output is {y.Dims[0]}x{y.Dims[1]}");
            }
        }
        else if (pixels > y.Dims[0])
        {
            throw new InvalidOperationException(
                $"ImageDecode: the image has {pixels} pixels ({image.Height}x{image.Width}), more than the compiled bound of {y.Dims[0]}");
        }

        int* output = (int*)y.P;
        long samples = pixels * image.Channels;
        var pixelBytes = image.Pixels.Span;
        for (long i = 0; i < samples; i++)
        {
            output[i] = pixelBytes[(int)i];
        }

        if (countSymbol is not null)
        {
            p.Symbols[countSymbol] = pixels;
            p.Symbols[heightSymbol!] = image.Height;
            p.Symbols[widthSymbol!] = image.Width;
        }
    }
}
