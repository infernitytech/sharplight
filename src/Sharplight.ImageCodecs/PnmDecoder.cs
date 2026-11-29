namespace Sharplight.ImageCodecs;

/// <summary>
/// Decodes Netpbm images (P1/P4 bitmaps, P2/P5 graymaps, P3/P6 pixmaps) like Pillow's PpmImagePlugin: samples are
/// rescaled to 0..255 as <c>round(value / maxval * 255)</c> (round half to even), bitmaps map 1 to black (0) and 0 to white (255).
/// </summary>
internal sealed class PnmDecoder
{
    private readonly byte[] data;
    private readonly long maxPixels;
    private int position;

    private PnmDecoder(byte[] data, long maxPixels)
    {
        this.data = data;
        this.maxPixels = maxPixels;
    }

    /// <summary>Decodes a P1-P6 stream to 1-channel gray (P1, P2, P4, P5) or 3-channel RGB (P3, P6).</summary>
    /// <param name="data">The Netpbm file.</param>
    /// <param name="maxPixels">The largest width · height accepted, checked before the pixels are allocated.</param>
    /// <exception cref="InvalidDataException">The stream is malformed or truncated.</exception>
    /// <exception cref="ImageTooLargeException">The header declares more than <paramref name="maxPixels"/> pixels.</exception>
    public static DecodedImage Decode(ReadOnlySpan<byte> data, long maxPixels = PixelLimit.None)
    {
        return new PnmDecoder(data.ToArray(), maxPixels).Run();
    }

    private DecodedImage Run()
    {
        if (data.Length < 2 || data[0] != 'P' || data[1] is < (byte)'1' or > (byte)'6')
        {
            throw new InvalidDataException("PNM: invalid magic number");
        }

        int kind = data[1] - '0';
        position = 2;
        int width = ReadHeaderNumber();
        int height = ReadHeaderNumber();
        bool bitmap = kind is 1 or 4;
        int maxValue = bitmap ? 1 : ReadHeaderNumber();
        if (width <= 0 || height <= 0 || maxValue is <= 0 or > 65535)
        {
            throw new InvalidDataException("PNM: invalid width, height or maxval");
        }

        PixelLimit.Check("PNM", width, height, maxPixels);
        int channels = kind is 3 or 6 ? 3 : 1;
        long count = (long)width * height * channels;
        if (count > int.MaxValue)
        {
            throw new InvalidDataException("PNM: image too large");
        }

        var pixels = new byte[count];
        switch (kind)
        {
            case 1:
                ReadAsciiBitmap(pixels);
                break;
            case 4:
                ReadBinaryBitmap(pixels, width, height);
                break;
            case 2 or 3:
                ReadAsciiSamples(pixels, maxValue);
                break;
            default:
                ReadBinarySamples(pixels, maxValue);
                break;
        }

        return new DecodedImage(width, height, channels, pixels);
    }

    /// <summary>Reads a decimal header field, skipping whitespace and <c>#</c> comments; consumes one trailing whitespace byte.</summary>
    private int ReadHeaderNumber()
    {
        SkipWhitespaceAndComments();
        long value = 0;
        int start = position;
        while (position < data.Length && data[position] is >= (byte)'0' and <= (byte)'9')
        {
            value = Math.Min((value * 10) + (data[position] - '0'), int.MaxValue);
            position++;
        }

        if (position == start)
        {
            throw new InvalidDataException("PNM: expected a number in the header");
        }

        if (position < data.Length && IsWhitespace(data[position]))
        {
            position++;
        }

        return (int)value;
    }

    private void SkipWhitespaceAndComments()
    {
        while (position < data.Length)
        {
            byte b = data[position];
            if (b == '#')
            {
                while (position < data.Length && data[position] != '\n' && data[position] != '\r')
                {
                    position++;
                }
            }
            else if (IsWhitespace(b))
            {
                position++;
            }
            else
            {
                return;
            }
        }
    }

    private void ReadAsciiBitmap(byte[] pixels)
    {
        for (int i = 0; i < pixels.Length; i++)
        {
            SkipWhitespaceAndComments();
            if (position >= data.Length)
            {
                throw new InvalidDataException("PNM: truncated bitmap data");
            }

            byte token = data[position++];
            if (token is not ((byte)'0' or (byte)'1'))
            {
                throw new InvalidDataException("PNM: invalid bitmap token");
            }

            pixels[i] = token == '1' ? (byte)0 : (byte)255;
        }
    }

    private void ReadBinaryBitmap(byte[] pixels, int width, int height)
    {
        int rowBytes = (width + 7) / 8;
        if ((long)rowBytes * height > data.Length - position)
        {
            throw new InvalidDataException("PNM: truncated bitmap data");
        }

        for (int y = 0; y < height; y++)
        {
            int row = position + (y * rowBytes);
            for (int x = 0; x < width; x++)
            {
                bool black = ((data[row + (x >> 3)] >> (7 - (x & 7))) & 1) != 0;
                pixels[(y * width) + x] = black ? (byte)0 : (byte)255;
            }
        }
    }

    private void ReadAsciiSamples(byte[] pixels, int maxValue)
    {
        for (int i = 0; i < pixels.Length; i++)
        {
            SkipWhitespaceAndComments();
            long value = 0;
            int start = position;
            while (position < data.Length && data[position] is >= (byte)'0' and <= (byte)'9')
            {
                value = Math.Min((value * 10) + (data[position] - '0'), int.MaxValue);
                position++;
            }

            if (position == start)
            {
                throw new InvalidDataException("PNM: truncated or invalid sample data");
            }

            if (value > maxValue)
            {
                throw new InvalidDataException($"PNM: sample {value} exceeds maxval {maxValue}");
            }

            pixels[i] = Scale((int)value, maxValue);
        }
    }

    private void ReadBinarySamples(byte[] pixels, int maxValue)
    {
        int bytesPerSample = maxValue < 256 ? 1 : 2;
        if ((long)pixels.Length * bytesPerSample > data.Length - position)
        {
            throw new InvalidDataException("PNM: truncated sample data");
        }

        for (int i = 0; i < pixels.Length; i++)
        {
            int offset = position + (i * bytesPerSample);
            int value = bytesPerSample == 1 ? data[offset] : (data[offset] << 8) | data[offset + 1];
            pixels[i] = Scale(Math.Min(value, maxValue), maxValue);
        }
    }

    /// <summary>Pillow's rescale: Python <c>round(value / maxval * 255)</c>, which rounds half to even on the double.</summary>
    private static byte Scale(int value, int maxValue)
    {
        if (maxValue == 255)
        {
            return (byte)value;
        }

        double scaled = value / (double)maxValue * 255;
        return (byte)Math.Round(scaled, MidpointRounding.ToEven);
    }

    private static bool IsWhitespace(byte b)
    {
        return b is (byte)' ' or (byte)'\t' or (byte)'\n' or (byte)'\r' or 0x0B or 0x0C;
    }
}
