namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>The tile-part headers and the concatenated packet data of one tile.</summary>
/// <param name="index">The tile index (raster order on the tile grid).</param>
internal sealed class TileData(int index)
{
    private readonly List<byte> data = [];

    /// <summary>The tile index.</summary>
    public int Index { get; } = index;

    /// <summary>Markers from the tile-part headers.</summary>
    public HeaderMarkers Markers { get; } = new();

    /// <summary>Number of tile-parts read so far.</summary>
    public int PartCount { get; private set; }

    /// <summary>Appends the bit stream of one tile-part (the bytes after its SOD marker).</summary>
    public void AppendPart(ReadOnlySpan<byte> body)
    {
        data.AddRange(body);
        PartCount++;
    }

    /// <summary>The packet data of all tile-parts in codestream order.</summary>
    public byte[] ToArray()
    {
        return [.. data];
    }
}
