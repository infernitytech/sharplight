namespace Sharplight.Import.Onnx.Images;

/// <summary>
/// Decodes an encoded image by sniffing its format. JPEG, Netpbm and TIFF use the decoders in this folder (bit-exact
/// with Pillow/libjpeg-turbo); PNG, BMP, GIF (first frame), PSD and TGA go through StbImageSharp.
/// </summary>
internal static class ImageCodecs
{
    /// <summary>Decodes <paramref name="data"/> to 8-bit gray (1 channel) or RGB (3 channels); alpha is dropped.</summary>
    /// <exception cref="NotSupportedException">The format (or a feature of it) is not supported.</exception>
    /// <exception cref="InvalidDataException">The data is malformed.</exception>
    public static DecodedImage Decode(ReadOnlySpan<byte> data)
    {
        if (data.Length < 2)
        {
            throw new InvalidDataException("image data is empty or truncated");
        }

        if (data[0] == 0xFF && data[1] == 0xD8)
        {
            return JpegDecoder.Decode(data);
        }

        if (data[0] == 'P' && data[1] is >= (byte)'1' and <= (byte)'6')
        {
            return PnmDecoder.Decode(data);
        }

        if (data.StartsWith("II*\0"u8) || data.StartsWith("MM\0*"u8))
        {
            return TiffDecoder.Decode(data);
        }

        string? unsupported = UnsupportedFormatName(data);
        if (unsupported is not null)
        {
            throw new NotSupportedException($"image format {unsupported} is not supported");
        }

        return StbImageDecoder.Decode(data, IsStbFormat(data));
    }

    /// <summary>Names well-known formats nothing here decodes.</summary>
    private static string? UnsupportedFormatName(ReadOnlySpan<byte> data)
    {
        if (data.StartsWith((ReadOnlySpan<byte>)[0x00, 0x00, 0x00, 0x0C, 0x6A, 0x50, 0x20, 0x20]))
        {
            return "JPEG 2000";
        }

        if (data.StartsWith((ReadOnlySpan<byte>)[0xFF, 0x4F, 0xFF, 0x51]))
        {
            return "JPEG 2000 (raw codestream)";
        }

        if (data.Length >= 12 && data.StartsWith("RIFF"u8) && data.Slice(8, 4).SequenceEqual("WEBP"u8))
        {
            return "WebP";
        }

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
