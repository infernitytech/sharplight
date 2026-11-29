namespace Sharplight.ImageCodecs.WebP;

/// <summary>Decodes a VP8L lossless bitstream (the payload of a WebP <c>VP8L</c> chunk, RFC 9649) to RGB.</summary>
internal sealed class Vp8LDecoder
{
    private const byte Signature = 0x2f;
    private const int LiteralCount = 256;
    private const int LengthCodeCount = 24;
    private const int DistanceCodeCount = 40;
    private const int CodeLengthCodeCount = 19;
    private const int CodeLengthLiterals = 16;
    private const int DefaultCodeLength = 8;
    private const int MaxColorCacheBits = 11;
    private const int ShortDistanceCount = 120;

    private readonly Vp8LBitReader reader;

    private Vp8LDecoder(byte[] data)
    {
        reader = new Vp8LBitReader(data);
    }

    /// <summary>Reads the image dimensions from a VP8L header without decoding.</summary>
    /// <exception cref="InvalidDataException">The data is not a VP8L bitstream.</exception>
    public static (int Width, int Height) ReadSize(ReadOnlySpan<byte> data)
    {
        if (data.Length < 5 || data[0] != Signature)
        {
            throw new InvalidDataException("VP8L signature is missing.");
        }

        uint bits = (uint)(data[1] | (data[2] << 8) | (data[3] << 16) | (data[4] << 24));
        if ((bits >> 29) != 0)
        {
            throw new InvalidDataException($"VP8L version {bits >> 29} is not supported.");
        }

        return ((int)(bits & 0x3fff) + 1, (int)((bits >> 14) & 0x3fff) + 1);
    }

    /// <summary>Decodes a VP8L bitstream to interleaved RGB (alpha is dropped).</summary>
    /// <param name="data">The VP8L chunk payload.</param>
    /// <param name="maxPixels">The largest width · height accepted, checked before the ARGB buffers are allocated.</param>
    /// <exception cref="InvalidDataException">The bitstream is malformed or truncated.</exception>
    /// <exception cref="ImageTooLargeException">The header declares more than <paramref name="maxPixels"/> pixels.</exception>
    public static DecodedImage Decode(ReadOnlySpan<byte> data, long maxPixels = PixelLimit.None)
    {
        (int width, int height) = ReadSize(data);
        PixelLimit.Check("WebP (VP8L)", width, height, maxPixels);
        var decoder = new Vp8LDecoder(data.ToArray());
        decoder.reader.Skip(8 + 14 + 14 + 1 + 3);
        uint[] argb = decoder.DecodeImageStream(width, height, isMainImage: true);
        byte[] rgb = new byte[width * height * 3];
        for (int i = 0; i < argb.Length; i++)
        {
            rgb[3 * i] = (byte)(argb[i] >> 16);
            rgb[3 * i + 1] = (byte)(argb[i] >> 8);
            rgb[3 * i + 2] = (byte)argb[i];
        }

        return new DecodedImage(width, height, 3, rgb);
    }

    /// <summary>
    /// Decodes an entropy-coded image. The main image may carry transforms and a meta prefix-code image; sub-images
    /// (transform data, entropy image, palette) use a single prefix-code group.
    /// </summary>
    private uint[] DecodeImageStream(int width, int height, bool isMainImage)
    {
        var transforms = new List<Vp8LTransform>();
        int codedWidth = width;
        if (isMainImage)
        {
            var seen = new HashSet<Vp8LTransformType>();
            while (reader.ReadBits(1) == 1)
            {
                Vp8LTransform transform = ReadTransform(ref codedWidth, height);
                if (!seen.Add(transform.Type))
                {
                    throw new InvalidDataException($"VP8L transform {transform.Type} appears twice.");
                }

                transforms.Add(transform);
            }
        }

        int cacheBits = 0;
        if (reader.ReadBits(1) == 1)
        {
            cacheBits = (int)reader.ReadBits(4);
            if (cacheBits < 1 || cacheBits > MaxColorCacheBits)
            {
                throw new InvalidDataException($"VP8L color cache size {cacheBits} is invalid.");
            }
        }

        uint[]? entropyImage = null;
        int entropyBits = 0;
        int groupCount = 1;
        if (isMainImage && reader.ReadBits(1) == 1)
        {
            entropyBits = (int)reader.ReadBits(3) + 2;
            int entropyWidth = Vp8LInverseTransforms.SubSampleSize(codedWidth, entropyBits);
            int entropyHeight = Vp8LInverseTransforms.SubSampleSize(height, entropyBits);
            entropyImage = DecodeImageStream(entropyWidth, entropyHeight, isMainImage: false);
            for (int i = 0; i < entropyImage.Length; i++)
            {
                entropyImage[i] = (entropyImage[i] >> 8) & 0xffff;
                groupCount = Math.Max(groupCount, (int)entropyImage[i] + 1);
            }
        }

        var groups = new Vp8LHuffmanCode[groupCount][];
        for (int g = 0; g < groupCount; g++)
        {
            groups[g] = ReadCodeGroup(cacheBits);
        }

        uint[] pixels = DecodePixels(codedWidth, height, groups, entropyImage, entropyBits, cacheBits);
        for (int t = transforms.Count - 1; t >= 0; t--)
        {
            pixels = Vp8LInverseTransforms.Apply(transforms[t], pixels, height);
        }

        return pixels;
    }

    private Vp8LTransform ReadTransform(ref int width, int height)
    {
        var type = (Vp8LTransformType)reader.ReadBits(2);
        int transformWidth = width;
        switch (type)
        {
            case Vp8LTransformType.Predictor:
            case Vp8LTransformType.CrossColor:
            {
                int bits = (int)reader.ReadBits(3) + 2;
                uint[] blocks = DecodeImageStream(
                    Vp8LInverseTransforms.SubSampleSize(width, bits), Vp8LInverseTransforms.SubSampleSize(height, bits), isMainImage: false);
                return new Vp8LTransform(type, transformWidth, bits, blocks);
            }

            case Vp8LTransformType.ColorIndexing:
            {
                int colorCount = (int)reader.ReadBits(8) + 1;
                int bits = colorCount > 16 ? 0 : colorCount > 4 ? 1 : colorCount > 2 ? 2 : 3;
                uint[] colors = DecodeImageStream(colorCount, 1, isMainImage: false);
                uint[] palette = new uint[1 << (8 >> bits)];
                palette[0] = colors[0];
                for (int i = 1; i < colorCount; i++)
                {
                    palette[i] = Vp8LInverseTransforms.AddPixels(colors[i], palette[i - 1]);
                }

                width = Vp8LInverseTransforms.SubSampleSize(width, bits);
                return new Vp8LTransform(type, transformWidth, bits, palette);
            }

            default:
                return new Vp8LTransform(type, transformWidth, 0, []);
        }
    }

    /// <summary>Reads the five prefix codes of a group: green + length + cache, red, blue, alpha, distance.</summary>
    private Vp8LHuffmanCode[] ReadCodeGroup(int cacheBits)
    {
        int cacheSize = cacheBits > 0 ? 1 << cacheBits : 0;
        return
        [
            ReadCode(LiteralCount + LengthCodeCount + cacheSize),
            ReadCode(LiteralCount),
            ReadCode(LiteralCount),
            ReadCode(LiteralCount),
            ReadCode(DistanceCodeCount),
        ];
    }

    private Vp8LHuffmanCode ReadCode(int alphabetSize)
    {
        int[] lengths = new int[alphabetSize];
        if (reader.ReadBits(1) == 1)
        {
            int symbolCount = (int)reader.ReadBits(1) + 1;
            int firstSymbolBits = reader.ReadBits(1) == 0 ? 1 : 8;
            SetSimpleLength(lengths, (int)reader.ReadBits(firstSymbolBits));
            if (symbolCount == 2)
            {
                SetSimpleLength(lengths, (int)reader.ReadBits(8));
            }
        }
        else
        {
            int[] codeLengthLengths = new int[CodeLengthCodeCount];
            int count = (int)reader.ReadBits(4) + 4;
            ReadOnlySpan<byte> order = Vp8LTables.CodeLengthCodeOrder;
            for (int i = 0; i < count; i++)
            {
                codeLengthLengths[order[i]] = (int)reader.ReadBits(3);
            }

            ReadCodeLengths(Vp8LHuffmanCode.FromLengths(codeLengthLengths), lengths);
        }

        ThrowIfPastEnd();
        return Vp8LHuffmanCode.FromLengths(lengths);
    }

    private static void SetSimpleLength(int[] lengths, int symbol)
    {
        if (symbol < lengths.Length)
        {
            lengths[symbol] = 1;
        }
    }

    private void ReadCodeLengths(Vp8LHuffmanCode lengthCode, int[] lengths)
    {
        int maxSymbol = lengths.Length;
        if (reader.ReadBits(1) == 1)
        {
            int lengthBits = 2 + 2 * (int)reader.ReadBits(3);
            maxSymbol = 2 + (int)reader.ReadBits(lengthBits);
            if (maxSymbol > lengths.Length)
            {
                throw new InvalidDataException("VP8L code length count exceeds the alphabet.");
            }
        }

        int previous = DefaultCodeLength;
        int symbol = 0;
        while (symbol < lengths.Length)
        {
            if (maxSymbol-- == 0)
            {
                break;
            }

            int code = lengthCode.ReadSymbol(reader);
            if (code < CodeLengthLiterals)
            {
                lengths[symbol++] = code;
                if (code != 0)
                {
                    previous = code;
                }

                continue;
            }

            int slot = code - CodeLengthLiterals;
            int extraBits = slot == 0 ? 2 : slot == 1 ? 3 : 7;
            int repeat = (int)reader.ReadBits(extraBits) + (slot == 2 ? 11 : 3);
            if (symbol + repeat > lengths.Length)
            {
                throw new InvalidDataException("VP8L code length repeat exceeds the alphabet.");
            }

            int value = slot == 0 ? previous : 0;
            lengths.AsSpan(symbol, repeat).Fill(value);
            symbol += repeat;
        }
    }

    private uint[] DecodePixels(int width, int height, Vp8LHuffmanCode[][] groups, uint[]? entropyImage, int entropyBits, int cacheBits)
    {
        int total = width * height;
        uint[] pixels = new uint[total];
        uint[] cache = new uint[cacheBits > 0 ? 1 << cacheBits : 0];
        int cacheShift = 32 - cacheBits;
        int entropyWidth = Vp8LInverseTransforms.SubSampleSize(width, entropyBits);
        int cached = 0;
        int position = 0;
        while (position < total)
        {
            int x = position % width;
            int y = position / width;
            Vp8LHuffmanCode[] group = entropyImage is null
                ? groups[0]
                : groups[entropyImage[(y >> entropyBits) * entropyWidth + (x >> entropyBits)]];
            int green = group[0].ReadSymbol(reader);
            if (green < LiteralCount)
            {
                uint red = (uint)group[1].ReadSymbol(reader);
                uint blue = (uint)group[2].ReadSymbol(reader);
                uint alpha = (uint)group[3].ReadSymbol(reader);
                pixels[position++] = (alpha << 24) | (red << 16) | ((uint)green << 8) | blue;
            }
            else if (green < LiteralCount + LengthCodeCount)
            {
                int length = ReadPrefixedValue(green - LiteralCount);
                int distance = PlaneCodeToDistance(width, ReadPrefixedValue(group[4].ReadSymbol(reader)));
                if (distance > position || length > total - position)
                {
                    throw new InvalidDataException("VP8L backward reference is out of range.");
                }

                for (int i = 0; i < length; i++)
                {
                    pixels[position] = pixels[position - distance];
                    position++;
                }
            }
            else
            {
                int key = green - LiteralCount - LengthCodeCount;
                if (key >= cache.Length)
                {
                    throw new InvalidDataException("VP8L color cache index is out of range.");
                }

                pixels[position++] = cache[key];
            }

            ThrowIfPastEnd();

            // Every decoded pixel enters the cache in order, so a lookup always sees all earlier pixels.
            if (cache.Length > 0)
            {
                for (; cached < position; cached++)
                {
                    cache[(0x1e35a7bdu * pixels[cached]) >> cacheShift] = pixels[cached];
                }
            }
        }

        return pixels;
    }

    /// <summary>Decodes a length or distance from its prefix symbol plus extra bits.</summary>
    private int ReadPrefixedValue(int symbol)
    {
        if (symbol < 4)
        {
            return symbol + 1;
        }

        int extraBits = (symbol - 2) >> 1;
        int offset = (2 + (symbol & 1)) << extraBits;
        return offset + (int)reader.ReadBits(extraBits) + 1;
    }

    private static int PlaneCodeToDistance(int width, int code)
    {
        if (code > ShortDistanceCount)
        {
            return code - ShortDistanceCount;
        }

        int mapped = Vp8LTables.DistanceMap[code - 1];
        int dy = mapped >> 4;
        int dx = 8 - (mapped & 0xf);
        return Math.Max(dy * width + dx, 1);
    }

    private void ThrowIfPastEnd()
    {
        if (reader.IsPastEnd)
        {
            throw new InvalidDataException("VP8L bitstream is truncated.");
        }
    }
}
