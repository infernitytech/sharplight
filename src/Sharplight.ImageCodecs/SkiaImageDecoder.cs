using SkiaSharp;

namespace Sharplight.ImageCodecs;

/// <summary>
/// Decodes image files with Skia's codecs (SkiaSharp): JPEG through libjpeg-turbo and WebP through libwebp, so both are bit-exact with Pillow
/// (#2296 checked baseline / progressive / gray JPEG and the libwebp fixtures), plus PNG, BMP, GIF (first frame), ICO and WBMP. The header's
/// size is checked against the pixel limit before anything image-sized is allocated. No color management: samples are returned as stored,
/// like Pillow (no ICC conversion, no EXIF rotation).
/// </summary>
internal static class SkiaImageDecoder
{
    /// <summary>Decodes to gray (1 channel, when the file stores gray) or RGB (3 channels); alpha goes to <paramref name="alpha"/> or is dropped.</summary>
    /// <param name="data">The encoded image (a complete file).</param>
    /// <param name="maxPixels">The largest width · height accepted, checked on the header.</param>
    /// <param name="wantAlpha">Return the alpha plane (and decode a gray file to RGB).</param>
    /// <param name="alpha">The opacity of every pixel, or <see langword="null"/> when every pixel is opaque or <paramref name="wantAlpha"/> is false.</param>
    /// <exception cref="NotSupportedException">The format is not one Skia decodes.</exception>
    /// <exception cref="ImageTooLargeException">The header declares more than <paramref name="maxPixels"/> pixels.</exception>
    /// <exception cref="InvalidDataException">The data is malformed or truncated.</exception>
    public static DecodedImage Decode(ReadOnlySpan<byte> data, long maxPixels, bool wantAlpha, out byte[]? alpha)
    {
        alpha = null;
        if (data.Length < 2)
        {
            throw new InvalidDataException("image data is empty or truncated");
        }

        // Formats Skia has no codec for are refused by their signature (a TIFF header would otherwise be tried as a camera raw file).
        if (UnsupportedFormatName(data) is { } unsupported)
        {
            throw new NotSupportedException($"image format {unsupported} is not supported");
        }

        using var encoded = SKData.CreateCopy(data);
        using var stream = new SKMemoryStream(encoded);
        using var codec = SKCodec.Create(stream, out SKCodecResult opened);
        if (codec is null)
        {
            throw opened is SKCodecResult.Unimplemented or SKCodecResult.CouldNotRewind
                ? new NotSupportedException("image format is not recognized or not supported")
                : new InvalidDataException($"image data is malformed or truncated ({opened})");
        }

        string format = codec.EncodedFormat.ToString().ToLowerInvariant();
        int width = codec.Info.Width;
        int height = codec.Info.Height;
        PixelLimit.Check(format, width, height, maxPixels);
        long pixels = (long)width * height;
        if (pixels <= 0 || pixels * 4 > int.MaxValue)
        {
            throw new NotSupportedException($"{format} image of {width}x{height} pixels is too large to decode");
        }

        if (codec.Info.ColorType == SKColorType.Gray8 && !wantAlpha)
        {
            var gray = BufferPool.Shared.Rent<byte>((int)pixels);
            try
            {
                Read(codec, new SKImageInfo(width, height, SKColorType.Gray8, SKAlphaType.Opaque), gray.Span, format);
            }
            catch
            {
                gray.Dispose();
                throw;
            }

            return new DecodedImage(width, height, 1, gray);
        }

        var rgba = BufferPool.Shared.Rent<byte>((int)(pixels * 4));
        try
        {
            Read(codec, new SKImageInfo(width, height, SKColorType.Rgba8888, SKAlphaType.Unpremul), rgba.Span, format);
            var rgb = BufferPool.Shared.Rent<byte>((int)(pixels * 3));
            var source = rgba.Span;
            var target = rgb.Span;
            bool opaque = true;
            for (int p = 0, s = 0, t = 0; p < pixels; p++, s += 4, t += 3)
            {
                target[t] = source[s];
                target[t + 1] = source[s + 1];
                target[t + 2] = source[s + 2];
                opaque &= source[s + 3] == 255;
            }

            if (wantAlpha && !opaque)
            {
                alpha = new byte[pixels];
                for (int p = 0; p < pixels; p++)
                {
                    alpha[p] = source[(p * 4) + 3];
                }
            }

            return new DecodedImage(width, height, 3, rgb);
        }
        finally
        {
            rgba.Dispose();
        }
    }

    private static unsafe void Read(SKCodec codec, SKImageInfo info, Span<byte> target, string format)
    {
        SKCodecResult result;
        fixed (byte* pointer = target)
        {
            result = codec.GetPixels(info, (IntPtr)pointer);
        }

        if (result != SKCodecResult.Success)
        {
            throw new InvalidDataException($"{format} image data is malformed or truncated ({result})");
        }
    }

    /// <summary>Names well-known formats Skia does not decode, for the error message.</summary>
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

        if (data.StartsWith((ReadOnlySpan<byte>)[0x00, 0x00, 0x00, 0x0C, 0x6A, 0x50, 0x20, 0x20]) || data.StartsWith((ReadOnlySpan<byte>)[0xFF, 0x4F, 0xFF, 0x51]))
        {
            return "JPEG 2000";
        }

        if (data.StartsWith("II*\0"u8) || data.StartsWith("MM\0*"u8))
        {
            return "TIFF";
        }

        if (data.Length >= 2 && data[0] == 'P' && data[1] is >= (byte)'1' and <= (byte)'6')
        {
            return "Netpbm";
        }

        if (data.StartsWith("8BPS"u8))
        {
            return "PSD";
        }

        return null;
    }
}
