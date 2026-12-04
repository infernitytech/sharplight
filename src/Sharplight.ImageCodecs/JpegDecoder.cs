using System.Buffers.Binary;

namespace Sharplight.ImageCodecs;

/// <summary>
/// Decodes baseline/extended sequential and progressive Huffman JPEG (8-bit, 1 or 3 components, any sampling factors)
/// bit-exactly like libjpeg-turbo's default decode (islow IDCT, fancy upsampling, ycc_rgb_convert), which is what Pillow uses.
/// </summary>
internal sealed class JpegDecoder
{
    private readonly byte[] data;
    private readonly long maxPixels;
    private readonly ushort[]?[] quantizationTables = new ushort[]?[4];
    private readonly JpegHuffmanTable?[] dcTables = new JpegHuffmanTable?[4];
    private readonly JpegHuffmanTable?[] acTables = new JpegHuffmanTable?[4];
    private JpegFrame? frame;
    private int restartInterval;
    private bool sawJfif;
    private int adobeTransform = -1;

    private JpegDecoder(byte[] data, long maxPixels)
    {
        this.data = data;
        this.maxPixels = maxPixels;
    }

    /// <summary>Decodes a JPEG stream to 1-channel gray or 3-channel RGB.</summary>
    /// <param name="data">The JPEG file.</param>
    /// <param name="maxPixels">The largest width · height accepted, checked at the SOF marker before the coefficient buffers are allocated.</param>
    /// <exception cref="InvalidDataException">The stream is malformed.</exception>
    /// <exception cref="ImageTooLargeException">The frame declares more than <paramref name="maxPixels"/> pixels.</exception>
    /// <exception cref="NotSupportedException">The stream uses an unsupported JPEG feature (arithmetic coding, lossless, 12-bit, CMYK, ...).</exception>
    public static DecodedImage Decode(ReadOnlySpan<byte> data, long maxPixels = PixelLimit.None)
    {
        return new JpegDecoder(data.ToArray(), maxPixels).Run();
    }

    private DecodedImage Run()
    {
        if (data.Length < 4 || data[0] != 0xFF || data[1] != 0xD8)
        {
            throw new InvalidDataException("JPEG: missing SOI marker");
        }

        int position = 2;
        bool sawScan = false;
        while (true)
        {
            (int marker, int next) = NextMarker(position);
            if (marker < 0 || marker == 0xD9)
            {
                break;
            }

            position = next;
            if (marker is >= 0xD0 and <= 0xD7 or 0x01)
            {
                continue;
            }

            int length = ReadSegmentLength(position);
            ReadOnlySpan<byte> segment = data.AsSpan(position + 2, length - 2);
            int segmentEnd = position + length;
            switch (marker)
            {
                case 0xC0 or 0xC1 or 0xC2:
                    ReadFrame(segment, marker == 0xC2);
                    position = segmentEnd;
                    break;
                case 0xC4:
                    ReadHuffmanTables(segment);
                    position = segmentEnd;
                    break;
                case 0xDB:
                    ReadQuantizationTables(segment);
                    position = segmentEnd;
                    break;
                case 0xDD:
                    restartInterval = BinaryPrimitives.ReadUInt16BigEndian(segment);
                    position = segmentEnd;
                    break;
                case 0xDA:
                    position = ReadScan(segment, segmentEnd);
                    sawScan = true;
                    break;
                case 0xE0:
                    sawJfif |= segment.Length >= 5 && segment[..5].SequenceEqual("JFIF\0"u8);
                    position = segmentEnd;
                    break;
                case 0xEE:
                    ReadAdobe(segment);
                    position = segmentEnd;
                    break;
                case 0xC3 or (>= 0xC5 and <= 0xC7) or (>= 0xC9 and <= 0xCB) or (>= 0xCD and <= 0xCF):
                    throw new NotSupportedException($"JPEG: SOF{marker - 0xC0} coding (lossless, hierarchical or arithmetic) is not supported");
                case 0xDC:
                    throw new NotSupportedException("JPEG: DNL marker (height defined after the first scan) is not supported");
                default:
                    position = segmentEnd;
                    break;
            }
        }

        if (frame is null || !sawScan)
        {
            throw new InvalidDataException("JPEG: no frame or scan data");
        }

        return Reconstruct(frame);
    }

    /// <summary>Finds the next marker at or after <paramref name="position"/>, skipping fill bytes and stray data like libjpeg.</summary>
    private (int Marker, int Next) NextMarker(int position)
    {
        while (position + 1 < data.Length)
        {
            if (data[position] == 0xFF && data[position + 1] != 0xFF && data[position + 1] != 0x00)
            {
                return (data[position + 1], position + 2);
            }

            position++;
        }

        return (-1, data.Length);
    }

    private int ReadSegmentLength(int position)
    {
        if (position + 2 > data.Length)
        {
            throw new InvalidDataException("JPEG: truncated marker segment");
        }

        int length = BinaryPrimitives.ReadUInt16BigEndian(data.AsSpan(position));
        if (length < 2 || position + length > data.Length)
        {
            throw new InvalidDataException("JPEG: invalid marker segment length");
        }

        return length;
    }

    private void ReadFrame(ReadOnlySpan<byte> segment, bool progressive)
    {
        if (frame is not null)
        {
            throw new InvalidDataException("JPEG: more than one frame");
        }

        if (segment.Length < 6)
        {
            throw new InvalidDataException("JPEG: truncated SOF segment");
        }

        if (segment[0] != 8)
        {
            throw new NotSupportedException($"JPEG: {segment[0]}-bit sample precision is not supported");
        }

        int height = BinaryPrimitives.ReadUInt16BigEndian(segment[1..]);
        int width = BinaryPrimitives.ReadUInt16BigEndian(segment[3..]);
        int count = segment[5];
        if (width == 0 || height == 0)
        {
            throw new InvalidDataException("JPEG: zero image dimension");
        }

        PixelLimit.Check("JPEG", width, height, maxPixels);

        if (count is not (1 or 3))
        {
            throw new NotSupportedException($"JPEG: {count}-component images (e.g. CMYK) are not supported");
        }

        if (segment.Length < 6 + (3 * count))
        {
            throw new InvalidDataException("JPEG: truncated SOF segment");
        }

        var components = new JpegComponent[count];
        for (int i = 0; i < count; i++)
        {
            ReadOnlySpan<byte> entry = segment.Slice(6 + (3 * i), 3);
            int h = entry[1] >> 4;
            int v = entry[1] & 15;
            if (h is < 1 or > 4 || v is < 1 or > 4 || entry[2] > 3)
            {
                throw new InvalidDataException("JPEG: invalid component sampling factors or quantization table");
            }

            components[i] = new JpegComponent(entry[0], h, v, entry[2]);
        }

        int hmax = components.Max(c => c.HorizontalSampling);
        int vmax = components.Max(c => c.VerticalSampling);
        int mcusPerLine = DivideRoundUp(width, 8 * hmax);
        int mcuRows = DivideRoundUp(height, 8 * vmax);
        long coefficients = components.Sum(c => (long)mcusPerLine * c.HorizontalSampling * mcuRows * c.VerticalSampling * 64);
        if (coefficients > Array.MaxLength / 2)
        {
            throw new InvalidDataException($"JPEG: image of {width}x{height} is too large");
        }

        foreach (JpegComponent component in components)
        {
            component.Width = DivideRoundUp(width * component.HorizontalSampling, hmax);
            component.Height = DivideRoundUp(height * component.VerticalSampling, vmax);
            component.BlocksPerLine = mcusPerLine * component.HorizontalSampling;
            component.BlocksPerColumn = mcuRows * component.VerticalSampling;
            component.Coefficients = new short[component.BlocksPerLine * component.BlocksPerColumn * 64];
        }

        frame = new JpegFrame(width, height, progressive, components, hmax, vmax, mcusPerLine, mcuRows);
    }

    private void ReadHuffmanTables(ReadOnlySpan<byte> segment)
    {
        while (segment.Length > 0)
        {
            if (segment.Length < 17)
            {
                throw new InvalidDataException("JPEG: truncated DHT segment");
            }

            int tableClass = segment[0] >> 4;
            int index = segment[0] & 15;
            ReadOnlySpan<byte> counts = segment.Slice(1, 16);
            int total = 0;
            foreach (byte count in counts)
            {
                total += count;
            }

            if (tableClass > 1 || index > 3 || total > 256 || segment.Length < 17 + total)
            {
                throw new InvalidDataException("JPEG: invalid DHT segment");
            }

            var table = new JpegHuffmanTable(counts, segment.Slice(17, total));
            if (tableClass == 0)
            {
                dcTables[index] = table;
            }
            else
            {
                acTables[index] = table;
            }

            segment = segment[(17 + total)..];
        }
    }

    private void ReadQuantizationTables(ReadOnlySpan<byte> segment)
    {
        while (segment.Length > 0)
        {
            int precision = segment[0] >> 4;
            int index = segment[0] & 15;
            int size = 1 + (precision == 0 ? 64 : 128);
            if (precision > 1 || index > 3 || segment.Length < size)
            {
                throw new InvalidDataException("JPEG: invalid DQT segment");
            }

            var table = new ushort[64];
            for (int k = 0; k < 64; k++)
            {
                int value = precision == 0 ? segment[1 + k] : BinaryPrimitives.ReadUInt16BigEndian(segment[(1 + (2 * k))..]);
                table[JpegScanDecoder.NaturalOrder[k]] = (ushort)value;
            }

            quantizationTables[index] = table;
            segment = segment[size..];
        }
    }

    private void ReadAdobe(ReadOnlySpan<byte> segment)
    {
        if (segment.Length >= 12 && segment[..5].SequenceEqual("Adobe"u8))
        {
            adobeTransform = segment[11];
        }
    }

    /// <summary>Parses an SOS header and decodes its entropy-coded data; returns the offset after the scan.</summary>
    private int ReadScan(ReadOnlySpan<byte> segment, int dataStart)
    {
        if (frame is null)
        {
            throw new InvalidDataException("JPEG: SOS before SOF");
        }

        int count = segment.Length > 0 ? segment[0] : 0;
        if (count is < 1 or > 4 || segment.Length < 4 + (2 * count))
        {
            throw new InvalidDataException("JPEG: invalid SOS segment");
        }

        var components = new JpegComponent[count];
        for (int i = 0; i < count; i++)
        {
            int id = segment[1 + (2 * i)];
            int tables = segment[2 + (2 * i)];
            JpegComponent component = frame.Components.FirstOrDefault(c => c.Id == id)
                ?? throw new InvalidDataException($"JPEG: scan references unknown component {id}");
            component.DcTable = tables >> 4;
            component.AcTable = tables & 15;
            if (component.DcTable > 3 || component.AcTable > 3)
            {
                throw new InvalidDataException("JPEG: invalid Huffman table selector");
            }

            component.Quantization ??= quantizationTables[component.QuantizationTable]
                ?? throw new InvalidDataException($"JPEG: undefined quantization table {component.QuantizationTable}");
            components[i] = component;
        }

        int selection = 1 + (2 * count);
        int spectralStart = segment[selection];
        int spectralEnd = segment[selection + 1];
        int approximationHigh = segment[selection + 2] >> 4;
        int approximationLow = segment[selection + 2] & 15;
        bool validProgressive = spectralStart <= spectralEnd && spectralEnd <= 63 && (spectralStart == 0 || count == 1)
            && (spectralStart > 0 || spectralEnd == 0) && approximationLow <= 13;
        if (frame.Progressive && !validProgressive)
        {
            throw new InvalidDataException("JPEG: invalid progressive scan parameters");
        }

        var decoder = new JpegScanDecoder(
            frame,
            components,
            dcTables,
            acTables,
            data,
            dataStart,
            (spectralStart, spectralEnd, approximationHigh, approximationLow));
        return decoder.Decode(restartInterval);
    }

    private DecodedImage Reconstruct(JpegFrame image)
    {
        var planes = new byte[image.Components.Length][];
        for (int i = 0; i < planes.Length; i++)
        {
            planes[i] = ReconstructComponent(image, image.Components[i]);
        }

        if (planes.Length == 1)
        {
            return new DecodedImage(image.Width, image.Height, 1, planes[0]);
        }

        var pixels = IsRgb(image) ? Interleave(planes) : JpegColorConverter.YCbCrToRgb(planes[0], planes[1], planes[2]);
        return new DecodedImage(image.Width, image.Height, 3, pixels);
    }

    /// <summary>Runs the IDCT over all blocks of a component and upsamples it to the full image size.</summary>
    private static byte[] ReconstructComponent(JpegFrame image, JpegComponent component)
    {
        int stride = component.BlocksPerLine * 8;
        var plane = new byte[stride * component.BlocksPerColumn * 8];
        ReadOnlySpan<ushort> quantization = component.Quantization ?? new ushort[64];
        for (int row = 0; row < component.BlocksPerColumn; row++)
        {
            for (int column = 0; column < component.BlocksPerLine; column++)
            {
                JpegIdct.Transform(component.Block(column, row), quantization, plane, (row * 8 * stride) + (column * 8), stride);
            }
        }

        int horizontalFactor = image.MaxHorizontalSampling / component.HorizontalSampling;
        int verticalFactor = image.MaxVerticalSampling / component.VerticalSampling;
        if (horizontalFactor * component.HorizontalSampling != image.MaxHorizontalSampling
            || verticalFactor * component.VerticalSampling != image.MaxVerticalSampling)
        {
            throw new NotSupportedException("JPEG: fractional sampling ratios are not supported");
        }

        return JpegUpsampler.Upsample(plane, stride, component.Width, component.Height, horizontalFactor, verticalFactor, image.Width, image.Height);
    }

    /// <summary>The color space libjpeg infers for 3 components (jdapimin.c default_decompress_parms).</summary>
    private bool IsRgb(JpegFrame image)
    {
        if (sawJfif)
        {
            return false;
        }

        if (adobeTransform >= 0)
        {
            return adobeTransform == 0;
        }

        JpegComponent[] c = image.Components;
        return c[0].Id == 'R' && c[1].Id == 'G' && c[2].Id == 'B';
    }

    private static PooledBuffer<byte> Interleave(byte[][] planes)
    {
        int pixels = planes[0].Length;
        var buffer = BufferPool.Shared.Rent<byte>(pixels * planes.Length);
        var output = buffer.Span;
        for (int i = 0; i < pixels; i++)
        {
            for (int c = 0; c < planes.Length; c++)
            {
                output[(i * planes.Length) + c] = planes[c][i];
            }
        }

        return buffer;
    }

    private static int DivideRoundUp(int value, int divisor)
    {
        return (value + divisor - 1) / divisor;
    }
}
