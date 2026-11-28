namespace Sharplight.ImageCodecs.WebP;

/// <summary>
/// Least-significant-bit-first reader of a VP8L bitstream. Reading beyond the data yields zero bits and sets
/// <see cref="IsPastEnd"/>, which the decoder treats as a truncated stream.
/// </summary>
internal sealed class Vp8LBitReader
{
    private readonly byte[] data;
    private int position;
    private ulong buffer;
    private int bufferedBits;

    /// <summary>Starts reading at the beginning of <paramref name="data"/>.</summary>
    public Vp8LBitReader(byte[] data)
    {
        this.data = data;
    }

    /// <summary>True once more bits were consumed than the stream holds.</summary>
    public bool IsPastEnd { get; private set; }

    /// <summary>Reads an unsigned value of <paramref name="count"/> (at most 32) bits.</summary>
    public uint ReadBits(int count)
    {
        uint value = PeekBits(count);
        Skip(count);
        return value;
    }

    /// <summary>Returns the next <paramref name="count"/> (at most 32) bits without consuming them; missing bits read as zero.</summary>
    public uint PeekBits(int count)
    {
        if (bufferedBits < count)
        {
            Fill();
        }

        return (uint)(buffer & ((1UL << count) - 1));
    }

    /// <summary>Consumes <paramref name="count"/> bits.</summary>
    public void Skip(int count)
    {
        if (bufferedBits < count)
        {
            Fill();
        }

        if (bufferedBits < count)
        {
            IsPastEnd = true;
            buffer = 0;
            bufferedBits = 0;
            return;
        }

        buffer >>= count;
        bufferedBits -= count;
    }

    private void Fill()
    {
        while (bufferedBits <= 56 && position < data.Length)
        {
            buffer |= (ulong)data[position++] << bufferedBits;
            bufferedBits += 8;
        }
    }
}
