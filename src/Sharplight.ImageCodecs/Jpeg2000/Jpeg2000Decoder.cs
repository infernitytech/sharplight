namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>
/// JPEG 2000 (ITU-T T.800 Part 1) decoder for JP2 files and raw codestreams, bit-exact with Pillow's OpenJPEG-based
/// <c>Image.open(f).convert("RGB")</c> for colour images and <c>convert("L")</c> for gray ones (full resolution, all layers).
/// Gray and gray + alpha images decode to 1 channel, RGB and RGBA to 3 (alpha dropped). Thread-safe (no shared state).
/// </summary>
internal static class Jpeg2000Decoder
{
    private const int GrayEnumeratedColorSpace = 17;
    private const int SrgbEnumeratedColorSpace = 16;
    private const int SyccEnumeratedColorSpace = 18;
    private const int EyccEnumeratedColorSpace = 24;
    private const int CmykEnumeratedColorSpace = 12;

    private static ReadOnlySpan<byte> Jp2Signature => [0x00, 0x00, 0x00, 0x0C, 0x6A, 0x50, 0x20, 0x20, 0x0D, 0x0A, 0x87, 0x0A];

    private static ReadOnlySpan<byte> CodestreamSignature => [0xFF, 0x4F, 0xFF, 0x51];

    /// <summary>Decodes a JP2 file or a raw JPEG 2000 codestream.</summary>
    /// <param name="data">The complete file.</param>
    /// <returns>The image with 1 (gray) or 3 (RGB) channels.</returns>
    /// <exception cref="InvalidDataException">The data is malformed.</exception>
    /// <exception cref="NotSupportedException">The file uses a feature this decoder does not implement.</exception>
    /// <param name="maxPixels">The largest width · height accepted, checked on the headers before the tile planes are allocated.</param>
    /// <exception cref="ImageTooLargeException">The JP2 header or the SIZ marker declares more than <paramref name="maxPixels"/> pixels.</exception>
    public static DecodedImage Decode(ReadOnlySpan<byte> data, long maxPixels = PixelLimit.None)
    {
        if (data.StartsWith(CodestreamSignature))
        {
            var codestream = CodestreamReader.Read(data, maxPixels);
            var image = codestream.Image;
            var mode = image.Components.Count switch
            {
                1 => image.Components[0].Precision > 8 ? PillowMode.Gray16 : PillowMode.Gray,
                2 => PillowMode.GrayAlpha,
                3 => PillowMode.Rgb,
                _ => PillowMode.Rgba,
            };
            return Decode(codestream, mode, ImageColorSpace.Unknown, image.Width - image.OffsetX, image.Height - image.OffsetY);
        }

        if (data.StartsWith(Jp2Signature))
        {
            var header = Jp2FileReader.Read(data);
            PixelLimit.Check("JPEG 2000", header.Width, header.Height, maxPixels);
            if (header.HasPalette)
            {
                throw new NotSupportedException("JP2 files with a palette (pclr box) are not supported");
            }

            var codestream = CodestreamReader.Read(data.Slice(header.CodestreamOffset, header.CodestreamLength), maxPixels);
            return Decode(codestream, ModeOf(header), ColorSpaceOf(header.EnumeratedColorSpace), header.Width, header.Height);
        }

        throw new InvalidDataException("data is neither a JP2 file nor a JPEG 2000 codestream");
    }

    /// <summary>Decodes all tiles of <paramref name="codestream"/> into an image of the given size.</summary>
    private static DecodedImage Decode(Codestream codestream, PillowMode mode, ImageColorSpace colorSpace, int width, int height)
    {
        var image = codestream.Image;
        var layout = PillowUnpacker.Select(mode, colorSpace, image.Components);
        int channels = mode is PillowMode.Rgb or PillowMode.Rgba ? 3 : 1;
        long size = (long)width * height * channels;
        if (size > Array.MaxLength)
        {
            throw new NotSupportedException($"JPEG 2000 image of {width}x{height} pixels is too large");
        }

        var pixels = new byte[size];
        var blockDecoder = new CodeBlockDecoder();
        foreach (var tile in codestream.Tiles)
        {
            var decoded = TileDecoder.Decode(codestream, tile, blockDecoder);
            PillowUnpacker.Unpack(decoded, image, layout, width, height, channels, pixels);
        }

        return new DecodedImage(width, height, channels, pixels);
    }

    /// <summary>The mode Pillow's JP2 header parser picks.</summary>
    private static PillowMode ModeOf(Jp2Header header)
    {
        return header.ComponentCount switch
        {
            1 => (header.BitsPerComponent & 0x7F) > 8 ? PillowMode.Gray16 : PillowMode.Gray,
            2 => PillowMode.GrayAlpha,
            3 => PillowMode.Rgb,
            4 => header.EnumeratedColorSpace == CmykEnumeratedColorSpace ? PillowMode.Cmyk : PillowMode.Rgba,
            _ => throw new InvalidDataException($"JP2 image header declares {header.ComponentCount} components"),
        };
    }

    /// <summary>The colour space OpenJPEG derives from the colr box.</summary>
    private static ImageColorSpace ColorSpaceOf(int? enumeratedColorSpace)
    {
        return enumeratedColorSpace switch
        {
            SrgbEnumeratedColorSpace => ImageColorSpace.Srgb,
            GrayEnumeratedColorSpace => ImageColorSpace.Gray,
            SyccEnumeratedColorSpace => ImageColorSpace.Sycc,
            EyccEnumeratedColorSpace => ImageColorSpace.Eycc,
            CmykEnumeratedColorSpace => ImageColorSpace.Cmyk,
            _ => ImageColorSpace.Unknown,
        };
    }
}
