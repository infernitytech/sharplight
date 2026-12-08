using Sharplight.Vision;

namespace Sharplight.ImageCodecs;

/// <summary>
/// Decodes an encoded image file to an <see cref="RgbImage"/> (8-bit RGB, the pixels every vision task takes) by sniffing its format: the one way an
/// application turns image bytes into an image. JPEG, JPEG 2000, WebP, Netpbm and TIFF use this library's own decoders (bit-exact with Pillow and the
/// libraries it wraps: libjpeg-turbo, OpenJPEG, libwebp); PNG, BMP, GIF (first frame), PSD and TGA go through StbImageSharp. Encoding PNG is
/// <see cref="Imaging.PngCodec"/>'s job. Thread-safe (no shared state).
/// </summary>
public static class ImageCodec
{
    /// <summary>Decodes an image file to 8-bit RGB; a gray image is replicated into the three channels, transparency is dropped.</summary>
    /// <param name="data">The encoded image (a complete file).</param>
    /// <param name="maxPixels">
    /// The largest width · height accepted. Checked against the header's dimensions before any image-sized buffer is allocated, so
    /// hostile headers (a tiny file declaring 16384x16384) fail fast; the default is no limit.
    /// </param>
    /// <exception cref="NotSupportedException">The format (or a feature of it) is not supported.</exception>
    /// <exception cref="ImageTooLargeException">The header declares more than <paramref name="maxPixels"/> pixels.</exception>
    /// <returns>The image; it owns its (pooled) pixels, so dispose it.</returns>
    /// <exception cref="InvalidDataException">The data is malformed.</exception>
    public static RgbImage Decode(ReadOnlySpan<byte> data, long maxPixels = PixelLimit.None)
    {
        var image = DecodeSamples(data, ImagePixelFormat.Rgb, maxPixels);
        return new RgbImage(image.Width, image.Height, image.TakePixels());
    }

    /// <summary>Decodes an image file to 8-bit RGB and returns its transparency as a separate plane.</summary>
    /// <param name="data">The encoded image (a complete file).</param>
    /// <param name="alpha">
    /// The opacity of every pixel, <c>Width · Height</c> bytes (255 opaque), for the formats read through StbImageSharp (PNG with an alpha channel or a
    /// <c>tRNS</c> chunk, GIF, BMP, PSD, TGA); <see langword="null"/> when the file has no transparency, every pixel is opaque, or the format's
    /// transparency is not read (WebP, TIFF).
    /// </param>
    /// <param name="maxPixels">The largest width · height accepted, checked before allocation (see <see cref="Decode(ReadOnlySpan{byte}, long)"/>).</param>
    /// <exception cref="NotSupportedException">The format (or a feature of it) is not supported.</exception>
    /// <exception cref="ImageTooLargeException">The header declares more than <paramref name="maxPixels"/> pixels.</exception>
    /// <exception cref="InvalidDataException">The data is malformed.</exception>
    public static RgbImage Decode(ReadOnlySpan<byte> data, out byte[]? alpha, long maxPixels = PixelLimit.None)
    {
        CheckLimit(maxPixels);
        if (data.Length >= 2 && IsStbFormat(data))
        {
            var (width, height, rgb, plane) = StbImageDecoder.DecodeWithAlpha(data, maxPixels);
            alpha = plane;
            return new RgbImage(width, height, PooledBuffer<byte>.FromArray(rgb));
        }

        alpha = null;
        return Decode(data, maxPixels);
    }

    /// <summary>Reads an image file to 8-bit RGB (see <see cref="Decode(ReadOnlySpan{byte}, long)"/>).</summary>
    /// <param name="path">The file.</param>
    /// <param name="maxPixels">The largest width · height accepted, checked before allocation.</param>
    /// <exception cref="NotSupportedException">The format (or a feature of it) is not supported.</exception>
    /// <exception cref="ImageTooLargeException">The header declares more than <paramref name="maxPixels"/> pixels.</exception>
    /// <exception cref="InvalidDataException">The data is malformed.</exception>
    public static RgbImage Read(string path, long maxPixels = PixelLimit.None) => Decode(File.ReadAllBytes(path), maxPixels);

    /// <summary>Decodes <paramref name="data"/> to 8-bit gray (1 channel) or RGB (3 channels) as stored; alpha is dropped (the ONNX <c>ImageDecoder</c> op).</summary>
    /// <param name="data">The encoded image (a complete file).</param>
    /// <param name="maxPixels">The largest width · height accepted, checked before allocation.</param>
    /// <returns>The image in its own channel count.</returns>
    /// <exception cref="NotSupportedException">The format (or a feature of it) is not supported.</exception>
    /// <exception cref="ImageTooLargeException">The header declares more than <paramref name="maxPixels"/> pixels.</exception>
    /// <exception cref="InvalidDataException">The data is malformed.</exception>
    internal static DecodedImage DecodeSamples(ReadOnlySpan<byte> data, long maxPixels = PixelLimit.None)
    {
        CheckLimit(maxPixels);
        if (data.Length < 2)
        {
            throw new InvalidDataException("image data is empty or truncated");
        }

        if (data[0] == 0xFF && data[1] == 0xD8)
        {
            return JpegDecoder.Decode(data, maxPixels);
        }

        if (data[0] == 'P' && data[1] is >= (byte)'1' and <= (byte)'6')
        {
            return PnmDecoder.Decode(data, maxPixels);
        }

        if (data.StartsWith("II*\0"u8) || data.StartsWith("MM\0*"u8))
        {
            return TiffDecoder.Decode(data, maxPixels);
        }

        if (data.StartsWith((ReadOnlySpan<byte>)[0x00, 0x00, 0x00, 0x0C, 0x6A, 0x50, 0x20, 0x20]) || data.StartsWith((ReadOnlySpan<byte>)[0xFF, 0x4F, 0xFF, 0x51]))
        {
            return Jpeg2000.Jpeg2000Decoder.Decode(data, maxPixels);
        }

        if (data.Length >= 12 && data.StartsWith("RIFF"u8) && data.Slice(8, 4).SequenceEqual("WEBP"u8))
        {
            return WebP.WebPDecoder.Decode(data, maxPixels);
        }

        string? unsupported = UnsupportedFormatName(data);
        if (unsupported is not null)
        {
            throw new NotSupportedException($"image format {unsupported} is not supported");
        }

        return StbImageDecoder.Decode(data, IsStbFormat(data), maxPixels);
    }

    /// <summary>Decodes <paramref name="data"/> and converts it to <paramref name="format"/> (3 channels, or 1 for grayscale).</summary>
    /// <param name="data">The encoded image (a complete file).</param>
    /// <param name="format">The channel layout of the result.</param>
    /// <param name="maxPixels">The largest width · height accepted, checked before allocation.</param>
    /// <returns>The image with <see cref="DecodedImage.Channels"/> 3 (RGB / BGR) or 1 (grayscale).</returns>
    /// <exception cref="NotSupportedException">The format (or a feature of it) is not supported.</exception>
    /// <exception cref="ImageTooLargeException">The header declares more than <paramref name="maxPixels"/> pixels.</exception>
    /// <exception cref="InvalidDataException">The data is malformed.</exception>
    internal static DecodedImage DecodeSamples(ReadOnlySpan<byte> data, ImagePixelFormat format, long maxPixels = PixelLimit.None)
    {
        var image = DecodeSamples(data, maxPixels);
        return format switch
        {
            ImagePixelFormat.Rgb => ToColor(image, bgr: false),
            ImagePixelFormat.Bgr => ToColor(image, bgr: true),
            ImagePixelFormat.Grayscale => ToGray(image),
            _ => throw new ArgumentOutOfRangeException(nameof(format)),
        };
    }

    private static void CheckLimit(long maxPixels)
    {
        if (maxPixels < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(maxPixels), maxPixels, "the pixel limit must be positive");
        }
    }

    /// <summary>RGB or BGR pixels; a gray image is replicated into the three channels.</summary>
    private static DecodedImage ToColor(DecodedImage image, bool bgr)
    {
        if (image.Channels == 3 && !bgr)
        {
            return image;
        }

        long pixels = (long)image.Width * image.Height;
        var buffer = BufferPool.Shared.Rent<byte>(checked((int)(pixels * 3)));
        var result = buffer.Span;
        var source = image.Pixels.Span;
        for (long p = 0; p < pixels; p++)
        {
            byte r, g, b;
            if (image.Channels == 1)
            {
                r = g = b = source[(int)p];
            }
            else
            {
                r = source[(int)(p * image.Channels)];
                g = source[(int)((p * image.Channels) + 1)];
                b = source[(int)((p * image.Channels) + 2)];
            }

            result[(int)(p * 3)] = bgr ? b : r;
            result[(int)((p * 3) + 1)] = g;
            result[(int)((p * 3) + 2)] = bgr ? r : b;
        }

        image.Owner?.Dispose();
        return new DecodedImage(image.Width, image.Height, 3, buffer);
    }

    /// <summary>Gray pixels; color is converted with ITU-R 601-2 luma in Pillow's fixed point (<c>convert("L")</c>).</summary>
    private static DecodedImage ToGray(DecodedImage image)
    {
        if (image.Channels == 1)
        {
            return image;
        }

        long pixels = (long)image.Width * image.Height;
        var buffer = BufferPool.Shared.Rent<byte>(checked((int)pixels));
        var result = buffer.Span;
        var source = image.Pixels.Span;
        for (long p = 0; p < pixels; p++)
        {
            long at = p * image.Channels;
            result[(int)p] = (byte)(((source[(int)at] * 19595) + (source[(int)(at + 1)] * 38470) + (source[(int)(at + 2)] * 7471) + 0x8000) >> 16);
        }

        image.Owner?.Dispose();
        return new DecodedImage(image.Width, image.Height, 1, buffer);
    }

    /// <summary>Names well-known formats nothing here decodes.</summary>
    private static string? UnsupportedFormatName(ReadOnlySpan<byte> data)
    {
        if (data.Length >= 12 && data.Slice(4, 4).SequenceEqual("ftyp"u8))
        {
            return "HEIF/AVIF";
        }

        if (data.StartsWith((ReadOnlySpan<byte>)[0xFF, 0x0A]) || data.StartsWith((ReadOnlySpan<byte>)[0x00, 0x00, 0x00, 0x0C, 0x4A, 0x58, 0x4C, 0x20]))
        {
            return "JPEG XL";
        }

        return null;
    }

    /// <summary>Formats with a signature that StbImageSharp decodes (TGA has none and is tried last).</summary>
    private static bool IsStbFormat(ReadOnlySpan<byte> data)
    {
        return data.StartsWith((ReadOnlySpan<byte>)[0x89, (byte)'P', (byte)'N', (byte)'G'])
            || data.StartsWith("BM"u8)
            || data.StartsWith("GIF8"u8)
            || data.StartsWith("8BPS"u8);
    }
}
