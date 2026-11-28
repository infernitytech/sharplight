namespace Sharplight.Import.Onnx.Images;

/// <summary>
/// Reads entropy-coded JPEG data MSB first, removing stuffed zero bytes. Like libjpeg it feeds zero bits once a marker
/// (or the end of the data) is reached, so a truncated scan decodes to flat blocks instead of failing.
/// </summary>
internal sealed class JpegBitReader
{
    private readonly byte[] data;
    private int position;
    private uint buffer;
    private int bitCount;
    private bool hitMarker;

    /// <summary>Starts reading at <paramref name="start"/>.</summary>
    public JpegBitReader(byte[] data, int start)
    {
        this.data = data;
        position = start;
    }

    /// <summary>Byte offset of the next unread byte (after the bits consumed so far are discarded).</summary>
    public int Position => position;

    /// <summary>Reads one bit.</summary>
    public int ReadBit()
    {
        if (bitCount == 0)
        {
            Fill();
        }

        bitCount--;
        return (int)((buffer >> bitCount) & 1);
    }

    /// <summary>Reads <paramref name="count"/> bits (0..16) as an unsigned value.</summary>
    public int ReadBits(int count)
    {
        int value = 0;
        for (int i = 0; i < count; i++)
        {
            value = (value << 1) | ReadBit();
        }

        return value;
    }

    /// <summary>Reads <paramref name="count"/> bits and sign-extends them as a JPEG magnitude category (HUFF_EXTEND).</summary>
    public int ReceiveExtend(int count)
    {
        if (count == 0)
        {
            return 0;
        }

        int value = ReadBits(count);
        return value < (1 << (count - 1)) ? value - (1 << count) + 1 : value;
    }

    /// <summary>Discards buffered bits and skips the next restart marker (RST0..RST7), if present.</summary>
    public void Restart()
    {
        bitCount = 0;
        buffer = 0;
        hitMarker = false;
        while (position + 1 < data.Length)
        {
            if (data[position] == 0xFF && data[position + 1] >= 0xD0 && data[position + 1] <= 0xD7)
            {
                position += 2;
                return;
            }

            if (data[position] == 0xFF && data[position + 1] != 0x00 && data[position + 1] != 0xFF)
            {
                // Another marker: leave it for the caller (missing restart marker).
                return;
            }

            position++;
        }
    }

    /// <summary>Discards buffered bits so <see cref="Position"/> points at the next marker.</summary>
    public void Finish()
    {
        bitCount = 0;
        buffer = 0;
    }

    private void Fill()
    {
        int next = 0;
        if (!hitMarker && position < data.Length)
        {
            int b = data[position];
            if (b == 0xFF)
            {
                // Any number of 0xFF fill bytes may precede the stuffed zero or the marker code.
                int scan = position + 1;
                while (scan < data.Length && data[scan] == 0xFF)
                {
                    scan++;
                }

                if (scan < data.Length && data[scan] == 0x00)
                {
                    next = 0xFF;
                    position = scan + 1;
                }
                else
                {
                    hitMarker = true;
                }
            }
            else
            {
                next = b;
                position++;
            }
        }

        buffer = (uint)next;
        bitCount = 8;
    }
}
