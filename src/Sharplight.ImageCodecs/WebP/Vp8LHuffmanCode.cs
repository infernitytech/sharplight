namespace Sharplight.ImageCodecs.WebP;

/// <summary>
/// Canonical prefix code of the VP8L format. Codes up to <see cref="TableBits"/> bits decode through a lookup table, longer
/// ones bit by bit. A code with a single used symbol decodes without reading bits.
/// </summary>
internal sealed class Vp8LHuffmanCode
{
    private const int TableBits = 8;
    private const int MaxLength = 15;

    /// <summary>Lookup entries: <c>symbol &lt;&lt; 4 | length</c>, or 0 for prefixes of longer codes.</summary>
    private readonly int[] table = new int[1 << TableBits];
    private readonly int[] lengthCounts = new int[MaxLength + 1];
    private readonly int[] firstCode = new int[MaxLength + 1];
    private readonly int[] firstIndex = new int[MaxLength + 1];
    private readonly int[] sortedSymbols;
    private readonly int singleSymbol = -1;

    private Vp8LHuffmanCode(ReadOnlySpan<int> codeLengths)
    {
        int used = 0;
        int lastUsed = 0;
        for (int symbol = 0; symbol < codeLengths.Length; symbol++)
        {
            int length = codeLengths[symbol];
            if (length > 0)
            {
                lengthCounts[length]++;
                used++;
                lastUsed = symbol;
            }
        }

        if (used == 0)
        {
            throw new InvalidDataException("VP8L prefix code has no symbols.");
        }

        sortedSymbols = new int[used];
        if (used == 1)
        {
            singleSymbol = lastUsed;
            return;
        }

        long kraft = 0;
        for (int length = 1; length <= MaxLength; length++)
        {
            kraft += (long)lengthCounts[length] << (MaxLength - length);
        }

        if (kraft != 1L << MaxLength)
        {
            throw new InvalidDataException("VP8L prefix code is not complete.");
        }

        int code = 0;
        int index = 0;
        for (int length = 1; length <= MaxLength; length++)
        {
            firstCode[length] = code;
            firstIndex[length] = index;
            index += lengthCounts[length];
            code = (code + lengthCounts[length]) << 1;
        }

        int[] next = (int[])firstIndex.Clone();
        for (int symbol = 0; symbol < codeLengths.Length; symbol++)
        {
            int length = codeLengths[symbol];
            if (length == 0)
            {
                continue;
            }

            int rank = next[length]++;
            sortedSymbols[rank] = symbol;
            if (length <= TableBits)
            {
                int canonical = firstCode[length] + rank - firstIndex[length];
                int reversed = (int)(ReverseBits((uint)canonical) >> (32 - length));
                for (int fill = reversed; fill < table.Length; fill += 1 << length)
                {
                    table[fill] = (symbol << 4) | length;
                }
            }
        }
    }

    /// <summary>Builds the code from per-symbol code lengths (0 = unused).</summary>
    /// <exception cref="InvalidDataException">The lengths do not form a complete prefix code.</exception>
    public static Vp8LHuffmanCode FromLengths(ReadOnlySpan<int> codeLengths) => new(codeLengths);

    /// <summary>Decodes one symbol.</summary>
    public int ReadSymbol(Vp8LBitReader reader)
    {
        if (singleSymbol >= 0)
        {
            return singleSymbol;
        }

        int entry = table[reader.PeekBits(TableBits)];
        if (entry != 0)
        {
            reader.Skip(entry & 15);
            return entry >> 4;
        }

        uint bits = reader.PeekBits(MaxLength);
        int code = 0;
        for (int length = 1; length <= MaxLength; length++)
        {
            code = (code << 1) | (int)((bits >> (length - 1)) & 1);
            int offset = code - firstCode[length];
            if (offset >= 0 && offset < lengthCounts[length])
            {
                reader.Skip(length);
                return sortedSymbols[firstIndex[length] + offset];
            }
        }

        throw new InvalidDataException("Invalid VP8L prefix code.");
    }

    private static uint ReverseBits(uint value)
    {
        uint result = 0;
        for (int i = 0; i < 32; i++)
        {
            result = (result << 1) | ((value >> i) & 1);
        }

        return result;
    }
}
