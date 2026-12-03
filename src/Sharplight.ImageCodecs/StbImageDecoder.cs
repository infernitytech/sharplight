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

    /// <summary>Decodes with StbImageSharp to RGB plus an alpha plane (the <c>tRNS</c> chunk of a PNG included).</summary>
    /// <param name="data">Encoded image in a format stb recognizes by its signature.</param>
    /// <param name="maxPixels">The largest width · height accepted, checked on the header before decoding.</param>
    /// <returns>The size, the RGB pixels and the opacity of every pixel, or a <see langword="null"/> plane when every pixel is opaque.</returns>
    /// <exception cref="InvalidDataException">The data failed to decode.</exception>
    /// <exception cref="ImageTooLargeException">The header declares more than <paramref name="maxPixels"/> pixels.</exception>
    public static (int Width, int Height, byte[] Rgb, byte[]? Alpha) DecodeWithAlpha(ReadOnlySpan<byte> data, long maxPixels = PixelLimit.None)
    {
        byte[] bytes = data.ToArray();
        if (maxPixels != PixelLimit.None)
        {
            CheckHeader(bytes, recognized: true, maxPixels);
        }

        ImageResult result;
        try
        {
            result = ImageResult.FromMemory(bytes, ColorComponents.RedGreenBlueAlpha);
        }
        catch (Exception exception) when (exception is not OutOfMemoryException)
        {
            throw new InvalidDataException($"image data is malformed: {exception.Message}", exception);
        }

        PixelLimit.Check("image", result.Width, result.Height, maxPixels);
        int pixels = result.Width * result.Height;
        var rgb = new byte[pixels * 3];
        var alpha = new byte[pixels];
        bool opaque = true;
        for (int i = 0; i < pixels; i++)
        {
            rgb[3 * i] = result.Data[4 * i];
            rgb[(3 * i) + 1] = result.Data[(4 * i) + 1];
            rgb[(3 * i) + 2] = result.Data[(4 * i) + 2];
            alpha[i] = result.Data[(4 * i) + 3];
            opaque &= alpha[i] == 255;
        }

        return (result.Width, result.Height, rgb, opaque ? null : alpha);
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
