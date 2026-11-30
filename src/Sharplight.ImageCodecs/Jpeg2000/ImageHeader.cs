namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>Image and tile geometry from the SIZ marker segment (T.800 A.5.1). All coordinates are on the reference grid.</summary>
internal sealed class ImageHeader
{
    /// <summary>Creates the header and derives the tile grid size.</summary>
    /// <param name="width">Xsiz.</param>
    /// <param name="height">Ysiz.</param>
    /// <param name="offsetX">XOsiz.</param>
    /// <param name="offsetY">YOsiz.</param>
    /// <param name="tileWidth">XTsiz.</param>
    /// <param name="tileHeight">YTsiz.</param>
    /// <param name="tileOffsetX">XTOsiz.</param>
    /// <param name="tileOffsetY">YTOsiz.</param>
    /// <param name="components">The components in codestream order.</param>
    public ImageHeader(
        int width,
        int height,
        int offsetX,
        int offsetY,
        int tileWidth,
        int tileHeight,
        int tileOffsetX,
        int tileOffsetY,
        IReadOnlyList<ImageComponent> components)
    {
        Width = width;
        Height = height;
        OffsetX = offsetX;
        OffsetY = offsetY;
        TileWidth = tileWidth;
        TileHeight = tileHeight;
        TileOffsetX = tileOffsetX;
        TileOffsetY = tileOffsetY;
        Components = components;
        TilesAcross = (int)CeilDiv(width - (long)tileOffsetX, tileWidth);
        TilesDown = (int)CeilDiv(height - (long)tileOffsetY, tileHeight);
    }

    /// <summary>Xsiz: right edge of the image area.</summary>
    public int Width { get; }

    /// <summary>Ysiz: bottom edge of the image area.</summary>
    public int Height { get; }

    /// <summary>XOsiz: left edge of the image area.</summary>
    public int OffsetX { get; }

    /// <summary>YOsiz: top edge of the image area.</summary>
    public int OffsetY { get; }

    /// <summary>XTsiz.</summary>
    public int TileWidth { get; }

    /// <summary>YTsiz.</summary>
    public int TileHeight { get; }

    /// <summary>XTOsiz.</summary>
    public int TileOffsetX { get; }

    /// <summary>YTOsiz.</summary>
    public int TileOffsetY { get; }

    /// <summary>The image components.</summary>
    public IReadOnlyList<ImageComponent> Components { get; }

    /// <summary>Number of tile columns.</summary>
    public int TilesAcross { get; }

    /// <summary>Number of tile rows.</summary>
    public int TilesDown { get; }

    /// <summary>Total number of tiles.</summary>
    public int TileCount => TilesAcross * TilesDown;

    /// <summary>Ceiling of <paramref name="value"/> / <paramref name="divisor"/> for non-negative values.</summary>
    public static long CeilDiv(long value, long divisor)
    {
        return (value + divisor - 1) / divisor;
    }
}
