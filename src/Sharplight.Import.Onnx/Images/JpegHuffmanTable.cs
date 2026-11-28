namespace Sharplight.Import.Onnx.Images;

/// <summary>A canonical JPEG Huffman table (DHT), decoded bit by bit with the per-length max-code scheme of libjpeg.</summary>
internal sealed class JpegHuffmanTable
{
    private const int MaxCodeLength = 16;

    private readonly int[] maxCode = new int[MaxCodeLength + 2];
    private readonly int[] valueOffset = new int[MaxCodeLength + 1];
    private readonly byte[] values;

    /// <summary>Builds the table from the DHT code-length counts and symbol values.</summary>
    /// <param name="counts">Number of codes of each length 1..16 (index 0 is length 1).</param>
    /// <param name="symbols">Symbols in code order.</param>
    public JpegHuffmanTable(ReadOnlySpan<byte> counts, ReadOnlySpan<byte> symbols)
    {
        values = symbols.ToArray();
        int code = 0;
        int index = 0;
        for (int length = 1; length <= MaxCodeLength; length++)
        {
            int count = counts[length - 1];
            if (count == 0)
            {
                maxCode[length] = -1;
            }
            else
            {
                valueOffset[length] = index - code;
                code += count;
                index += count;
                maxCode[length] = code - 1;
            }

            if (code > (1 << length))
            {
                throw new InvalidDataException("JPEG: invalid Huffman table");
            }

            code <<= 1;
        }

        // Sentinel so that a corrupt code always terminates the search.
        maxCode[MaxCodeLength + 1] = int.MaxValue;
    }

    /// <summary>Decodes one symbol from the bit stream.</summary>
    public int Decode(JpegBitReader reader)
    {
        int code = reader.ReadBit();
        int length = 1;
        while (code > maxCode[length])
        {
            if (length == MaxCodeLength)
            {
                throw new InvalidDataException("JPEG: corrupt Huffman code");
            }

            code = (code << 1) | reader.ReadBit();
            length++;
        }

        return values[code + valueOffset[length]];
    }
}
