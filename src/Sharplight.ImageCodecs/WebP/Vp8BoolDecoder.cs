using System.Numerics;

namespace Sharplight.ImageCodecs.WebP;

/// <summary>
/// VP8 boolean entropy decoder (RFC 6386 section 7). Bytes are loaded one at a time when the window runs dry; reading past the
/// end shifts in zeros once and sets <see cref="IsPastEnd"/>, which the caller checks at the same points libwebp does.
/// </summary>
internal sealed class Vp8BoolDecoder
{
    private readonly byte[] data;
    private readonly int end;
    private int position;
    private uint value;
    private int range = 255;
    private int bits = -8;

    /// <summary>Starts decoding <paramref name="length"/> bytes of <paramref name="data"/> at <paramref name="offset"/>.</summary>
    public Vp8BoolDecoder(byte[] data, int offset, int length)
    {
        this.data = data;
        position = offset;
        end = offset + length;
        LoadByte();
    }

    /// <summary>True once decoding needed bits beyond the end of the partition.</summary>
    public bool IsPastEnd { get; private set; }

    /// <summary>Decodes one boolean whose probability of being false is <paramref name="probability"/> / 256.</summary>
    public bool ReadBit(int probability)
    {
        if (bits < 0)
        {
            LoadByte();
        }

        int split = 1 + (((range - 1) * probability) >> 8);
        uint window = value >> bits;
        bool bit = window >= (uint)split;
        if (bit)
        {
            range -= split;
            value -= (uint)split << bits;
        }
        else
        {
            range = split;
        }

        int shift = 7 - BitOperations.Log2((uint)range);
        range <<= shift;
        bits -= shift;
        return bit;
    }

    /// <summary>Decodes an even-probability flag.</summary>
    public bool ReadFlag() => ReadBit(128);

    /// <summary>Decodes an unsigned <paramref name="count"/>-bit literal, most significant bit first.</summary>
    public int ReadLiteral(int count)
    {
        int result = 0;
        for (int i = 0; i < count; i++)
        {
            result = (result << 1) | (ReadFlag() ? 1 : 0);
        }

        return result;
    }

    /// <summary>Decodes a <paramref name="count"/>-bit magnitude followed by a sign flag.</summary>
    public int ReadSigned(int count)
    {
        int magnitude = ReadLiteral(count);
        return ReadFlag() ? -magnitude : magnitude;
    }

    /// <summary>Decodes a presence flag and, if set, a signed <paramref name="count"/>-bit value; 0 otherwise.</summary>
    public int ReadOptionalSigned(int count) => ReadFlag() ? ReadSigned(count) : 0;

    private void LoadByte()
    {
        if (position < end)
        {
            value = (value << 8) | data[position++];
            bits += 8;
        }
        else if (!IsPastEnd)
        {
            value <<= 8;
            bits += 8;
            IsPastEnd = true;
        }
        else
        {
            bits = 0;
        }
    }
}
