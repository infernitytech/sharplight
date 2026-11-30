using StbImageSharp;

namespace Sharplight.ImageCodecs;

/// <summary>Adapts StbImageSharp (PNG, BMP, GIF, PSD, TGA) to <see cref="DecodedImage"/>, dropping alpha.</summary>
internal static class StbImageDecoder
{
    /// <summary>Decodes with StbImageSharp.</summary>
    /// <param name="data">Encoded image.</param>
    /// <param name="recognized">The signature identified a format stb handles: failures are malformed data, not an unknown format.</param>
    /// <param name="maxPixels">The largest width · height accepted, checked on the header (<c>ImageInfo.FromStream</c>) before decoding.</param>
    /// <exception cref="InvalidDataException">A recognized format failed to decode.</exception>
    /// <exception cref="NotSupportedException">The format was not recognized.</exception>
    /// <exception cref="ImageTooLargeException">The header declares more than <paramref name="maxPixels"/> pixels.</exception>
    public static DecodedImage Decode(ReadOnlySpan<byte> data, bool recognized, long maxPixels = PixelLimit.None)
    {
        byte[] bytes = data.ToArray();
        if (maxPixels != PixelLimit.None)
        {
            CheckHeader(bytes, recognized, maxPixels);
        }

        ImageResult result;
        try
        {
            result = ImageResult.FromMemory(bytes, ColorComponents.Default);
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
        PixelLimit.Check("image", result.Width, result.Height, maxPixels);
        return new DecodedImage(result.Width, result.Height, channels, DropAlpha(result.Data, stride, channels));
    }

    /// <summary>
    /// Reads the header with <c>ImageInfo.FromStream</c> and applies the limit before stb allocates. A header stb cannot read fails here
    /// too: with a limit nothing is decoded unchecked.
    /// </summary>
    private static void CheckHeader(byte[] bytes, bool recognized, long maxPixels)
    {
        ImageInfo? info;
        try
        {
            using var stream = new MemoryStream(bytes, writable: false);
            info = ImageInfo.FromStream(stream);
        }
        catch (Exception exception) when (exception is not OutOfMemoryException)
        {
            info = null;
        }

        if (info is not { } header)
        {
            throw recognized
                ? new InvalidDataException("image header is malformed or truncated")
                : new NotSupportedException("image format is not recognized or not supported");
        }

        PixelLimit.Check("image", header.Width, header.Height, maxPixels);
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
