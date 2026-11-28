namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>Reads packet header bits with the bit-stuffing rule of T.800 B.10.1 (7 bits follow a 0xFF byte).</summary>
/// <param name="data">The tile's packet data.</param>
/// <param name="start">Position of the packet header.</param>
internal sealed class PacketHeaderReader(byte[] data, int start)
{
    private int position = start;
    private uint buffer;
    private int bitsLeft;

    /// <summary>Position after the last byte consumed so far.</summary>
    public int Position => position;

    /// <summary>Reads one bit; past the end of the data it reads zeros.</summary>
    public int ReadBit()
    {
        if (bitsLeft == 0)
        {
            LoadByte();
        }

        bitsLeft--;
        return (int)((buffer >> bitsLeft) & 1);
    }

    /// <summary>Reads <paramref name="count"/> bits (at most 32), most significant first.</summary>
    public uint ReadBits(int count)
    {
        uint value = 0;
        for (int i = 0; i < count; i++)
        {
            value = (value << 1) | (uint)ReadBit();
        }

        return value;
    }

    /// <summary>Ends the header: skips the stuffed byte that follows a final 0xFF.</summary>
    public void AlignToByte()
    {
        if ((buffer & 0xFF) == 0xFF)
        {
            LoadByte();
        }

        bitsLeft = 0;
    }

    /// <summary>Shifts the next byte into the buffer.</summary>
    private void LoadByte()
    {
        buffer = (buffer << 8) & 0xFFFF;
        bitsLeft = buffer == 0xFF00 ? 7 : 8;
        if (position < data.Length)
        {
            buffer |= data[position];
            position++;
        }
    }
}
