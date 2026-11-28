using StbImageSharp;

namespace Sharplight.Import.Onnx.Images;

/// <summary>Adapts StbImageSharp (PNG, BMP, GIF, PSD, TGA) to <see cref="DecodedImage"/>, dropping alpha.</summary>
internal static class StbImageDecoder
{
    /// <summary>Decodes with StbImageSharp.</summary>
    /// <param name="data">Encoded image.</param>
    /// <param name="recognized">The signature identified a format stb handles: failures are malformed data, not an unknown format.</param>
    /// <exception cref="InvalidDataException">A recognized format failed to decode.</exception>
    /// <exception cref="NotSupportedException">The format was not recognized.</exception>
    public static DecodedImage Decode(ReadOnlySpan<byte> data, bool recognized)
    {
        ImageResult result;
        try
        {
            result = ImageResult.FromMemory(data.ToArray(), ColorComponents.Default);
        }
        catch (Exception exception) when (exception is not OutOfMemoryException)
        {
            if (recognized)
            {
                throw new InvalidDataException($"image data is malformed: {exception.Message}", exception);
            }

            throw new NotSupportedException("image format is not recognized or not supported", exception);
        }

        int stride = result.Comp switch
        {
            ColorComponents.Grey => 1,
            ColorComponents.GreyAlpha => 2,
            ColorComponents.RedGreenBlue => 3,
            _ => 4,
        };
        int channels = stride <= 2 ? 1 : 3;
        return new DecodedImage(result.Width, result.Height, channels, DropAlpha(result.Data, stride, channels));
    }

    private static byte[] DropAlpha(byte[] source, int stride, int channels)
    {
        if (stride == channels)
        {
            return source;
        }

        int pixels = source.Length / stride;
        var output = new byte[pixels * channels];
        for (int i = 0; i < pixels; i++)
        {
            source.AsSpan(i * stride, channels).CopyTo(output.AsSpan(i * channels));
        }

        return output;
    }
}
