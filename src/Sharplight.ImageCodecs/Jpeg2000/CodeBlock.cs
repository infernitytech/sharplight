namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>A code-block: its area in sub-band coordinates and the coded data received for it so far.</summary>
/// <param name="x0">Left edge in sub-band coordinates.</param>
/// <param name="y0">Top edge in sub-band coordinates.</param>
/// <param name="x1">Right edge (exclusive).</param>
/// <param name="y1">Bottom edge (exclusive).</param>
internal sealed class CodeBlock(int x0, int y0, int x1, int y1)
{
    private const int InitialLengthBits = 3;

    private byte[] data = [];
    private int dataLength;

    /// <summary>Left edge in sub-band coordinates.</summary>
    public int X0 { get; } = x0;

    /// <summary>Top edge in sub-band coordinates.</summary>
    public int Y0 { get; } = y0;

    /// <summary>Width in samples.</summary>
    public int Width { get; } = x1 - x0;

    /// <summary>Height in samples.</summary>
    public int Height { get; } = y1 - y0;

    /// <summary>Number of magnitude bit-planes coded (M_b minus the missing most significant bit-planes).</summary>
    public int BitPlanes { get; set; }

    /// <summary>The current Lblock value (number of bits of a one-pass segment length).</summary>
    public int LengthBits { get; set; } = InitialLengthBits;

    /// <summary>The codeword segments in coding order.</summary>
    public List<CodewordSegment> Segments { get; } = [];

    /// <summary>Contributions announced by the current packet header: segment index, passes and byte count.</summary>
    public List<(int Segment, int Passes, int Length)> Pending { get; } = [];

    /// <summary>The coded data of all segments, concatenated.</summary>
    public ReadOnlySpan<byte> Data => data.AsSpan(0, dataLength);

    /// <summary>Appends coded bytes from a packet body.</summary>
    public void AppendData(ReadOnlySpan<byte> bytes)
    {
        if (dataLength + bytes.Length > data.Length)
        {
            Array.Resize(ref data, Math.Max(dataLength + bytes.Length, data.Length * 2));
        }

        bytes.CopyTo(data.AsSpan(dataLength));
        dataLength += bytes.Length;
    }
}
