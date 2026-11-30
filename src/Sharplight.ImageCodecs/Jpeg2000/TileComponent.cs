namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>One component of one tile: its area on the component grid and its resolution levels.</summary>
internal sealed class TileComponent
{
    /// <summary>Creates the tile-component of the tile [tileX0, tileX1) x [tileY0, tileY1) (reference grid).</summary>
    public TileComponent(
        ImageComponent component,
        long tileX0,
        long tileY0,
        long tileX1,
        long tileY1,
        ComponentCodingStyle style,
        QuantizationStyle quantization,
        int regionOfInterestShift)
    {
        Component = component;
        Style = style;
        RegionOfInterestShift = regionOfInterestShift;
        X0 = (int)ImageHeader.CeilDiv(tileX0, component.SubsamplingX);
        Y0 = (int)ImageHeader.CeilDiv(tileY0, component.SubsamplingY);
        X1 = (int)ImageHeader.CeilDiv(tileX1, component.SubsamplingX);
        Y1 = (int)ImageHeader.CeilDiv(tileY1, component.SubsamplingY);
        Resolutions = new ResolutionLevel[style.DecompositionLevels + 1];
        for (int r = 0; r < Resolutions.Length; r++)
        {
            Resolutions[r] = new ResolutionLevel(this, r, component.Precision, quantization);
        }
    }

    /// <summary>The SIZ parameters of the component.</summary>
    public ImageComponent Component { get; }

    /// <summary>The coding style in effect for this tile-component.</summary>
    public ComponentCodingStyle Style { get; }

    /// <summary>The RGN max-shift value (0 when no region of interest is signalled).</summary>
    public int RegionOfInterestShift { get; }

    /// <summary>Left edge on the component grid.</summary>
    public int X0 { get; }

    /// <summary>Top edge on the component grid.</summary>
    public int Y0 { get; }

    /// <summary>Right edge (exclusive).</summary>
    public int X1 { get; }

    /// <summary>Bottom edge (exclusive).</summary>
    public int Y1 { get; }

    /// <summary>Width in samples.</summary>
    public int Width => X1 - X0;

    /// <summary>Height in samples.</summary>
    public int Height => Y1 - Y0;

    /// <summary>The resolution levels, lowest first.</summary>
    public ResolutionLevel[] Resolutions { get; }
}
