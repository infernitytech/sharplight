namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>Reads the raw (bypass) coding passes of T.800 D.6: plain bits with a stuffed 0 bit after each 0xFF byte.</summary>
internal sealed class RawBitDecoder
{
    private byte[] data = [];
    private int position;
    private int end;
    private int current;
    private int counter;

    /// <summary>Starts reading <paramref name="segment"/> (copied).</summary>
    public void Start(ReadOnlySpan<byte> segment)
    {
        if (data.Length < segment.Length)
        {
            data = new byte[Math.Max(segment.Length, data.Length * 2)];
        }

        segment.CopyTo(data);
        position = 0;
        end = segment.Length;
        current = 0;
        counter = 0;
    }

    /// <summary>Reads one bit; past the end of the segment it reads ones.</summary>
    public int Decode()
    {
        if (counter == 0)
        {
            if (current == 0xFF)
            {
                int next = ByteAt(position);
                if (next > 0x8F)
                {
                    counter = 8;
                }
                else
                {
                    current = next;
                    position++;
                    counter = 7;
                }
            }
            else
            {
                current = ByteAt(position);
                position++;
                counter = 8;
            }
        }

        counter--;
        return (current >> counter) & 1;
    }

    /// <summary>The segment byte at <paramref name="index"/>, or 0xFF past its end.</summary>
    private int ByteAt(int index)
    {
        return index < end ? data[index] : 0xFF;
    }
}
