using System.Buffers;
using System.Text;

namespace Sharplight.Text;

/// <summary>
/// Unicode normalization (UAX #15: NFC, NFD, NFKC, NFKD) in managed code, from tables generated out of the Unicode Character
/// Database (<see cref="UnicodeVersion"/>; tools/unicode/gen-normalization-data.py). Use it instead of
/// <see cref="string.Normalize(NormalizationForm)"/> wherever the result feeds a model (#646): .NET normalizes through ICU on
/// Linux, and with <c>InvariantGlobalization=true</c> (no ICU, e.g. the NativeAOT C library) <c>string.Normalize</c> silently
/// returns its input unchanged, so token ids would depend on whether — and which — ICU is installed. This class gives the
/// same result everywhere. Unpaired surrogates pass through unchanged (where <c>string.Normalize</c> throws).
/// </summary>
/// <remarks>
/// Text is processed segment by segment: a segment starts at a character that is stable under the form on its own ("inert":
/// combining class 0, no decomposition, quick check Yes) and ends before the next one, and only segments holding a character
/// that is not inert are rewritten. Thread-safe.
/// </remarks>
internal static partial class UnicodeNormalizer
{
    private const int SBase = 0xAC00;
    private const int LBase = 0x1100;
    private const int VBase = 0x1161;
    private const int TBase = 0x11A7;
    private const int LCount = 19;
    private const int VCount = 21;
    private const int TCount = 28;
    private const int NCount = VCount * TCount;
    private const int SCount = LCount * NCount;

    // Bits per BMP char (4 per char, 16 chars per ulong): 0 = inert under NFC, 1 = NFD, 2 = NFKC, 3 = NFKD.
    private static readonly ulong[] s_inertBmp = BuildInert();

    // Combining class of every BMP char.
    private static readonly byte[] s_cccBmp = BuildCcc();

    // Index into the decomposition tables + 1 of every BMP char (0 = no decomposition).
    private static readonly ushort[] s_decompositionBmp = BuildDecompositionIndex();

    private static readonly Dictionary<long, int> s_compositions = BuildCompositions();

    /// <summary>Returns <paramref name="text"/> in normalization form <paramref name="form"/>; the same instance when it already is.</summary>
    public static string Normalize(string text, NormalizationForm form)
    {
        ArgumentNullException.ThrowIfNull(text);
        int bit = FormBit(form);
        int i = NextUnsettled(text, 0, bit);
        if (i == text.Length)
        {
            return text;
        }

        bool compat = form is NormalizationForm.FormKC or NormalizationForm.FormKD;
        bool compose = form is NormalizationForm.FormC or NormalizationForm.FormKC;
        var builder = new StringBuilder(text.Length + 16);
        int[] buffer = ArrayPool<int>.Shared.Rent(64);
        bool changed = false;
        int done = 0;
        try
        {
            while (i < text.Length)
            {
                // Everything in [done, i) is inert, so the segment starts at the unit before i (which may compose with what
                // follows) and ends before the next inert unit.
                int start = i == done ? i : (i - 1 > done && char.IsLowSurrogate(text[i - 1]) && char.IsHighSurrogate(text[i - 2]) ? i - 2 : i - 1);
                int end = i + UnitLength(text, i);
                while (end < text.Length && !IsInertAt(text, end, bit, out _))
                {
                    end += UnitLength(text, end);
                }

                builder.Append(text, done, start - done);
                var segment = text.AsSpan(start, end - start);
                int count = Decompose(segment, compat, ref buffer);
                SortCanonically(buffer.AsSpan(0, count));
                if (compose)
                {
                    count = Compose(buffer.AsSpan(0, count));
                }

                int before = builder.Length;
                for (int k = 0; k < count; k++)
                {
                    AppendCodePoint(builder, buffer[k]);
                }

                changed |= !SameAs(builder, before, segment);
                done = end;
                i = NextUnsettled(text, end, bit);
            }

            if (!changed)
            {
                return text;
            }

            builder.Append(text, done, text.Length - done);
            return builder.ToString();
        }
        finally
        {
            ArrayPool<int>.Shared.Return(buffer);
        }
    }

    /// <summary>Whether <paramref name="text"/> is in normalization form <paramref name="form"/>.</summary>
    public static bool IsNormalized(string text, NormalizationForm form) =>
        ReferenceEquals(Normalize(text, form), text);

    /// <summary>
    /// Quick check: true when every character of <paramref name="text"/> is stable under <paramref name="form"/> on its own, so
    /// the text is normalized; false when it may not be (then call <see cref="Normalize"/>, which returns the same instance
    /// for normalized text). Allocation-free.
    /// </summary>
    public static bool IsStable(ReadOnlySpan<char> text, NormalizationForm form)
    {
        int bit = FormBit(form);
        foreach (char c in text)
        {
            if (c >= 0xA0 && (char.IsSurrogate(c) || !IsInertBmp(c, bit)))
            {
                return false;
            }
        }

        return true;
    }

    // Bits: 0 = NFC, 1 = NFD, 2 = NFKC, 3 = NFKD.
    private static int FormBit(NormalizationForm form) => form switch
    {
        NormalizationForm.FormC => 0,
        NormalizationForm.FormD => 1,
        NormalizationForm.FormKC => 2,
        NormalizationForm.FormKD => 3,
        _ => throw new ArgumentException($"Unsupported normalization form {form}.", nameof(form)),
    };

    private static bool SameAs(StringBuilder builder, int start, ReadOnlySpan<char> segment)
    {
        if (builder.Length - start != segment.Length)
        {
            return false;
        }

        for (int k = 0; k < segment.Length; k++)
        {
            if (builder[start + k] != segment[k])
            {
                return false;
            }
        }

        return true;
    }

    private static int UnitLength(string text, int i) =>
        char.IsHighSurrogate(text[i]) && i + 1 < text.Length && char.IsLowSurrogate(text[i + 1]) ? 2 : 1;

    private static bool IsInertBmp(char c, int bit) => ((s_inertBmp[c >> 4] >> (((c & 15) * 4) + bit)) & 1) != 0;

    // Whether the unit (char or surrogate pair) at i is inert; unpaired surrogates are (combining class 0, never composed).
    private static bool IsInertAt(string text, int i, int bit, out int length)
    {
        char c = text[i];
        length = 1;
        if (!char.IsSurrogate(c))
        {
            return IsInertBmp(c, bit);
        }

        if (!char.IsHighSurrogate(c) || i + 1 >= text.Length || !char.IsLowSurrogate(text[i + 1]))
        {
            return true;
        }

        length = 2;
        int cp = char.ConvertToUtf32(c, text[i + 1]);
        return CombiningClass(cp) == 0 && FindDecomposition(cp) < 0 && !InQuickCheckRanges(cp, bit);
    }

    // Index of the first unit at or after from that is not inert; text.Length when all are.
    private static int NextUnsettled(string text, int from, int bit)
    {
        int i = from;
        while (i < text.Length)
        {
            if (text[i] < 0xA0)
            {
                i++;
                continue;
            }

            if (!IsInertAt(text, i, bit, out int length))
            {
                return i;
            }

            i += length;
        }

        return text.Length;
    }

    private static bool InQuickCheckRanges(int cp, int bit)
    {
        ReadOnlySpan<int> ranges = bit switch
        {
            0 => NfcQuickCheckRanges,
            2 => NfkcQuickCheckRanges,
            _ => ReadOnlySpan<int>.Empty,
        };
        for (int i = 0; i < ranges.Length; i += 2)
        {
            if (cp >= ranges[i] && cp <= ranges[i + 1])
            {
                return true;
            }
        }

        return false;
    }

    private static int Decompose(ReadOnlySpan<char> text, bool compat, ref int[] buffer)
    {
        int count = 0;
        for (int i = 0; i < text.Length; i++)
        {
            int cp = text[i];
            if (char.IsHighSurrogate(text[i]) && i + 1 < text.Length && char.IsLowSurrogate(text[i + 1]))
            {
                cp = char.ConvertToUtf32(text[i], text[i + 1]);
                i++;
            }

            if (count + 32 > buffer.Length)
            {
                int[] larger = ArrayPool<int>.Shared.Rent(buffer.Length * 2);
                buffer.AsSpan(0, count).CopyTo(larger);
                ArrayPool<int>.Shared.Return(buffer);
                buffer = larger;
            }

            int s = cp - SBase;
            if ((uint)s < SCount)
            {
                buffer[count++] = LBase + (s / NCount);
                buffer[count++] = VBase + (s % NCount / TCount);
                if (s % TCount != 0)
                {
                    buffer[count++] = TBase + (s % TCount);
                }

                continue;
            }

            int index = FindDecomposition(cp);
            int packed = index < 0 ? 0 : (compat ? CompatibilityDecompositions[index] : CanonicalDecompositions[index]);
            if (packed == 0)
            {
                buffer[count++] = cp;
                continue;
            }

            var mapped = DecompositionData.Slice(packed >> 5, packed & 31);
            mapped.CopyTo(buffer.AsSpan(count));
            count += mapped.Length;
        }

        return count;
    }

    // Canonical ordering: a stable sort by combining class of every run of non-starters.
    private static void SortCanonically(Span<int> text)
    {
        for (int i = 1; i < text.Length; i++)
        {
            int ccc = CombiningClass(text[i]);
            if (ccc == 0)
            {
                continue;
            }

            int j = i;
            int cp = text[i];
            while (j > 0 && CombiningClass(text[j - 1]) > ccc)
            {
                text[j] = text[j - 1];
                j--;
            }

            text[j] = cp;
        }
    }

    // The canonical composition algorithm of UAX #15 section 3.11, in place; returns the new length.
    private static int Compose(Span<int> text)
    {
        if (text.Length == 0)
        {
            return 0;
        }

        int starterPos = 0;
        int starter = text[0];
        int lastClass = CombiningClass(starter);
        if (lastClass != 0)
        {
            lastClass = 256; // no starter yet: nothing composes until the first one
        }

        int length = 1;
        for (int i = 1; i < text.Length; i++)
        {
            int cp = text[i];
            int ccc = CombiningClass(cp);
            int composite = lastClass < ccc || lastClass == 0 ? ComposePair(starter, cp) : -1;
            if (composite >= 0)
            {
                text[starterPos] = composite;
                starter = composite;
                continue;
            }

            if (ccc == 0)
            {
                starterPos = length;
                starter = cp;
            }

            lastClass = ccc;
            text[length++] = cp;
        }

        return length;
    }

    private static int ComposePair(int first, int second)
    {
        int l = first - LBase;
        if ((uint)l < LCount)
        {
            int v = second - VBase;
            return (uint)v < VCount ? SBase + (((l * VCount) + v) * TCount) : -1;
        }

        int s = first - SBase;
        if ((uint)s < SCount && s % TCount == 0)
        {
            int t = second - TBase;
            return t > 0 && t < TCount ? first + t : -1;
        }

        return s_compositions.TryGetValue(((long)first << 21) | (uint)second, out int composite) ? composite : -1;
    }

    private static int CombiningClass(int cp)
    {
        if (cp < 0x10000)
        {
            return s_cccBmp[cp];
        }

        int index = CccKeys.BinarySearch(cp);
        return index >= 0 ? CccValues[index] : 0;
    }

    private static int FindDecomposition(int cp) =>
        cp < 0x10000 ? s_decompositionBmp[cp] - 1 : DecompositionKeys.BinarySearch(cp);

    private static void AppendCodePoint(StringBuilder builder, int cp)
    {
        if (cp < 0x10000)
        {
            builder.Append((char)cp);
        }
        else
        {
            cp -= 0x10000;
            builder.Append((char)(0xD800 + (cp >> 10)));
            builder.Append((char)(0xDC00 + (cp & 0x3FF)));
        }
    }

    private static ulong[] BuildInert()
    {
        var inert = new ulong[0x10000 / 16];
        Array.Fill(inert, ulong.MaxValue);
        foreach (int cp in CccKeys)
        {
            Clear(inert, cp, 0b1111);
        }

        var keys = DecompositionKeys;
        var canonical = CanonicalDecompositions;
        for (int i = 0; i < keys.Length; i++)
        {
            Clear(inert, keys[i], canonical[i] != 0 ? 0b1111 : 0b1100);
        }

        // Hangul syllables decompose (NFD / NFKD); under NFC / NFKC their quick check is Yes, and the jamo they compose with
        // are Maybe.
        for (int cp = SBase; cp < SBase + SCount; cp++)
        {
            Clear(inert, cp, 0b1010);
        }

        ClearRanges(inert, NfcQuickCheckRanges, 0b0001);
        ClearRanges(inert, NfkcQuickCheckRanges, 0b0100);
        for (int cp = 0xD800; cp <= 0xDFFF; cp++)
        {
            Clear(inert, cp, 0b1111);
        }

        return inert;
    }

    private static void ClearRanges(ulong[] inert, ReadOnlySpan<int> ranges, int forms)
    {
        for (int i = 0; i < ranges.Length; i += 2)
        {
            for (int cp = ranges[i]; cp <= ranges[i + 1]; cp++)
            {
                Clear(inert, cp, forms);
            }
        }
    }

    private static void Clear(ulong[] inert, int cp, int forms)
    {
        if (cp < 0x10000)
        {
            inert[cp >> 4] &= ~((ulong)forms << ((cp & 15) * 4));
        }
    }

    private static byte[] BuildCcc()
    {
        var ccc = new byte[0x10000];
        var keys = CccKeys;
        var values = CccValues;
        for (int i = 0; i < keys.Length && keys[i] < 0x10000; i++)
        {
            ccc[keys[i]] = values[i];
        }

        return ccc;
    }

    private static ushort[] BuildDecompositionIndex()
    {
        var index = new ushort[0x10000];
        var keys = DecompositionKeys;
        for (int i = 0; i < keys.Length && keys[i] < 0x10000; i++)
        {
            index[keys[i]] = checked((ushort)(i + 1));
        }

        return index;
    }

    private static Dictionary<long, int> BuildCompositions()
    {
        var keys = CompositionKeys;
        var values = CompositionValues;
        var compositions = new Dictionary<long, int>(keys.Length);
        for (int i = 0; i < keys.Length; i++)
        {
            compositions[keys[i]] = values[i];
        }

        return compositions;
    }
}
