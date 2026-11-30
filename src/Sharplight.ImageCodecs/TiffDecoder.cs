using System.Buffers.Binary;

namespace Sharplight.ImageCodecs;

/// <summary>
/// Decodes the first image of a baseline TIFF: little or big endian, strips or tiles, chunky planar configuration,
/// 8-bit gray (WhiteIsZero/BlackIsZero), 1-bit bilevel and 8-bit RGB (extra samples such as alpha are dropped),
/// uncompressed, PackBits, LZW or Deflate, with optional horizontal differencing (predictor 2).
/// </summary>
internal sealed class TiffDecoder
{
    private const int TagWidth = 256;
    private const int TagHeight = 257;
    private const int TagBitsPerSample = 258;
    private const int TagCompression = 259;
    private const int TagPhotometric = 262;
    private const int TagStripOffsets = 273;
    private const int TagSamplesPerPixel = 277;
    private const int TagRowsPerStrip = 278;
    private const int TagStripByteCounts = 279;
    private const int TagPlanarConfiguration = 284;
    private const int TagPredictor = 317;
    private const int TagTileWidth = 322;
    private const int TagTileLength = 323;
    private const int TagTileOffsets = 324;
    private const int TagTileByteCounts = 325;

    private const long MaxSmallLimitTilePixels = 1 << 20;

    private readonly byte[] data;
    private readonly long maxPixels;
    private readonly bool bigEndian;
    private readonly Dictionary<int, uint[]> tags = [];

    private TiffDecoder(byte[] data, long maxPixels)
    {
        this.data = data;
        this.maxPixels = maxPixels;
        bigEndian = data[0] == 'M';
    }

    /// <summary>Decodes the first IFD of a TIFF stream to 1-channel gray or 3-channel RGB.</summary>
    /// <param name="data">The TIFF file.</param>
    /// <param name="maxPixels">The largest width · height accepted, checked before the strip / tile buffers are allocated.</param>
    /// <exception cref="ImageTooLargeException">The IFD declares more than <paramref name="maxPixels"/> pixels (or tiles that large).</exception>
    /// <exception cref="InvalidDataException">The stream is malformed or truncated.</exception>
    /// <exception cref="NotSupportedException">The image uses an unsupported layout, bit depth, photometric interpretation or compression.</exception>
    public static DecodedImage Decode(ReadOnlySpan<byte> data, long maxPixels = PixelLimit.None)
    {
        bool little = data.Length >= 8 && data[0] == 'I' && data[1] == 'I' && data[2] == 42 && data[3] == 0;
        bool big = data.Length >= 8 && data[0] == 'M' && data[1] == 'M' && data[2] == 0 && data[3] == 42;
        if (!little && !big)
        {
            throw new InvalidDataException("TIFF: invalid header (BigTIFF is not supported)");
        }

        return new TiffDecoder(data.ToArray(), maxPixels).Run();
    }

    private DecodedImage Run()
    {
        ReadDirectory(ReadUInt32(4));
        int width = (int)Single(TagWidth, 0);
        int height = (int)Single(TagHeight, 0);
        int samples = (int)Single(TagSamplesPerPixel, 1);
        int compression = (int)Single(TagCompression, 1);
        int photometric = (int)Single(TagPhotometric, uint.MaxValue);
        int predictor = (int)Single(TagPredictor, 1);
        int bits = tags.TryGetValue(TagBitsPerSample, out uint[]? bitValues) ? (int)bitValues[0] : 1;
        PixelLimit.Check("TIFF", width, height, maxPixels);
        if (width <= 0 || height <= 0 || samples < 1 || (long)width * height * samples > int.MaxValue)
        {
            throw new InvalidDataException("TIFF: invalid image dimensions");
        }

        Validate(samples, bits, photometric, predictor, bitValues);
        int channels = photometric == 2 ? 3 : 1;
        byte[] raw = tags.ContainsKey(TagTileOffsets)
            ? ReadTiles(width, height, samples, bits, compression)
            : ReadStrips(width, height, samples, bits, compression);
        int rowBytes = ((width * samples * bits) + 7) / 8;
        if (predictor == 2)
        {
            UndoHorizontalDifferencing(raw, rowBytes, height, samples);
        }

        var pixels = new byte[width * height * channels];
        for (int y = 0; y < height; y++)
        {
            ConvertRow(raw.AsSpan(y * rowBytes, rowBytes), pixels.AsSpan(y * width * channels, width * channels), width, samples, bits, photometric);
        }

        return new DecodedImage(width, height, channels, pixels);
    }

    private static void Validate(int samples, int bits, int photometric, int predictor, uint[]? bitValues)
    {
        if (bitValues is not null && bitValues.Any(b => b != bits))
        {
            throw new NotSupportedException("TIFF: mixed bits per sample are not supported");
        }

        bool gray = photometric is 0 or 1 && (bits == 8 || (bits == 1 && samples == 1));
        bool rgb = photometric == 2 && bits == 8 && samples >= 3;
        if (!gray && !rgb)
        {
            throw new NotSupportedException($"TIFF: photometric interpretation {photometric} with {samples} samples of {bits} bits is not supported");
        }

        if (predictor is not (1 or 2) || (predictor == 2 && bits != 8))
        {
            throw new NotSupportedException($"TIFF: predictor {predictor} is not supported");
        }
    }

    private void ReadDirectory(uint offset)
    {
        if (offset + 2L > data.Length)
        {
            throw new InvalidDataException("TIFF: IFD offset out of range");
        }

        int count = ReadUInt16((int)offset);
        if (offset + 2L + (12L * count) > data.Length)
        {
            throw new InvalidDataException("TIFF: truncated IFD");
        }

        for (int i = 0; i < count; i++)
        {
            int entry = (int)offset + 2 + (12 * i);
            int tag = ReadUInt16(entry);
            int type = ReadUInt16(entry + 2);
            uint valueCount = ReadUInt32(entry + 4);
            int size = type switch
            {
                1 or 2 or 6 or 7 => 1,
                3 or 8 => 2,
                4 or 9 => 4,
                _ => 0,
            };
            if (size == 0 || valueCount > int.MaxValue / 4)
            {
                continue;
            }

            long byteCount = size * (long)valueCount;
            long valueOffset = byteCount <= 4 ? entry + 8 : ReadUInt32(entry + 8);
            if (valueOffset + byteCount > data.Length)
            {
                throw new InvalidDataException($"TIFF: tag {tag} data out of range");
            }

            var values = new uint[valueCount];
            for (int k = 0; k < values.Length; k++)
            {
                int at = (int)valueOffset + (k * size);
                values[k] = size switch
                {
                    1 => data[at],
                    2 => (uint)ReadUInt16(at),
                    _ => ReadUInt32(at),
                };
            }

            tags[tag] = values;
        }

        if (Single(TagPlanarConfiguration, 1) != 1)
        {
            throw new NotSupportedException("TIFF: planar configuration 2 (separate planes) is not supported");
        }
    }

    private byte[] ReadStrips(int width, int height, int samples, int bits, int compression)
    {
        uint[] offsets = Required(TagStripOffsets);
        uint[]? counts = tags.GetValueOrDefault(TagStripByteCounts);
        int rowsPerStrip = (int)Math.Min(Single(TagRowsPerStrip, uint.MaxValue), (uint)height);
        int rowBytes = ((width * samples * bits) + 7) / 8;
        var raw = new byte[rowBytes * height];
        for (int strip = 0; strip < offsets.Length; strip++)
        {
            int firstRow = strip * rowsPerStrip;
            if (firstRow >= height)
            {
                break;
            }

            int rows = Math.Min(rowsPerStrip, height - firstRow);
            ReadOnlySpan<byte> input = Chunk(offsets, counts, strip, rows * rowBytes, compression);
            TiffDecompressor.Decompress(compression, input, raw.AsSpan(firstRow * rowBytes, rows * rowBytes));
        }

        return raw;
    }

    private byte[] ReadTiles(int width, int height, int samples, int bits, int compression)
    {
        uint[] offsets = Required(TagTileOffsets);
        uint[]? counts = tags.GetValueOrDefault(TagTileByteCounts);
        int tileWidth = (int)Single(TagTileWidth, 0);
        int tileHeight = (int)Single(TagTileLength, 0);
        if (tileWidth <= 0 || tileHeight <= 0 || bits != 8)
        {
            throw new NotSupportedException("TIFF: only 8-bit tiles with a valid tile size are supported");
        }

        // A tile may be larger than the image, but not unboundedly: up to the pixel limit, or 1024x1024 for small limits.
        PixelLimit.Check("TIFF tile", tileWidth, tileHeight, Math.Max(maxPixels, MaxSmallLimitTilePixels));
        if ((long)tileWidth * tileHeight * samples > Array.MaxLength)
        {
            throw new InvalidDataException("TIFF: tile size is too large");
        }

        int tilesAcross = (width + tileWidth - 1) / tileWidth;
        int tilesDown = (height + tileHeight - 1) / tileHeight;
        int tileRowBytes = tileWidth * samples;
        int rowBytes = width * samples;
        var raw = new byte[rowBytes * height];
        var tile = new byte[tileRowBytes * tileHeight];
        for (int index = 0; index < Math.Min(offsets.Length, tilesAcross * tilesDown); index++)
        {
            Array.Clear(tile);
            ReadOnlySpan<byte> input = Chunk(offsets, counts, index, tile.Length, compression);
            TiffDecompressor.Decompress(compression, input, tile);
            int left = index % tilesAcross * tileWidth;
            int top = index / tilesAcross * tileHeight;
            int copyBytes = Math.Min(tileWidth, width - left) * samples;
            for (int y = 0; y < tileHeight && top + y < height; y++)
            {
                tile.AsSpan(y * tileRowBytes, copyBytes).CopyTo(raw.AsSpan(((top + y) * rowBytes) + (left * samples)));
            }
        }

        return raw;
    }

    /// <summary>The compressed bytes of strip or tile <paramref name="index"/>, clamped to the file.</summary>
    private ReadOnlySpan<byte> Chunk(uint[] offsets, uint[]? counts, int index, int decodedSize, int compression)
    {
        long offset = offsets[index];
        long count = counts is not null && index < counts.Length ? counts[index] : compression == 1 ? decodedSize : data.Length - offset;
        if (offset >= data.Length)
        {
            throw new InvalidDataException("TIFF: strip or tile offset out of range");
        }

        return data.AsSpan((int)offset, (int)Math.Min(count, data.Length - offset));
    }

    private static void UndoHorizontalDifferencing(byte[] raw, int rowBytes, int height, int samples)
    {
        for (int y = 0; y < height; y++)
        {
            Span<byte> row = raw.AsSpan(y * rowBytes, rowBytes);
            for (int i = samples; i < row.Length; i++)
            {
                row[i] = (byte)(row[i] + row[i - samples]);
            }
        }
    }

    private static void ConvertRow(ReadOnlySpan<byte> input, Span<byte> output, int width, int samples, int bits, int photometric)
    {
        byte invert = photometric == 0 ? (byte)255 : (byte)0;
        if (bits == 1)
        {
            for (int x = 0; x < width; x++)
            {
                bool set = ((input[x >> 3] >> (7 - (x & 7))) & 1) != 0;
                output[x] = (byte)((set ? 255 : 0) ^ invert);
            }

            return;
        }

        int channels = output.Length / width;
        for (int x = 0; x < width; x++)
        {
            for (int c = 0; c < channels; c++)
            {
                output[(x * channels) + c] = (byte)(input[(x * samples) + c] ^ invert);
            }
        }
    }

    private uint Single(int tag, uint fallback)
    {
        return tags.TryGetValue(tag, out uint[]? values) && values.Length > 0 ? values[0] : fallback;
    }

    private uint[] Required(int tag)
    {
        return tags.TryGetValue(tag, out uint[]? values) && values.Length > 0
            ? values
            : throw new InvalidDataException($"TIFF: required tag {tag} is missing");
    }

    private int ReadUInt16(int offset)
    {
        ReadOnlySpan<byte> span = data.AsSpan(offset, 2);
        return bigEndian ? BinaryPrimitives.ReadUInt16BigEndian(span) : BinaryPrimitives.ReadUInt16LittleEndian(span);
    }

    private uint ReadUInt32(int offset)
    {
        ReadOnlySpan<byte> span = data.AsSpan(offset, 4);
        return bigEndian ? BinaryPrimitives.ReadUInt32BigEndian(span) : BinaryPrimitives.ReadUInt32LittleEndian(span);
    }
}
