namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>The coding parameters in effect for one tile after applying the marker precedence of T.800 A.6.</summary>
/// <param name="CodingStyle">The tile-wide coding style (tile COD, else main COD).</param>
/// <param name="ComponentStyles">Per component: tile COC, tile COD, main COC, main COD (first present).</param>
/// <param name="Quantizations">Per component: tile QCC, tile QCD, main QCC, main QCD (first present).</param>
/// <param name="RegionOfInterestShifts">Per component: tile RGN, else main RGN, else 0.</param>
/// <param name="Volumes">The progression volumes: the POCs (main then tile, as OpenJPEG accumulates them) or the default order.</param>
internal sealed record TileCodingParameters(
    CodingStyle CodingStyle,
    ComponentCodingStyle[] ComponentStyles,
    QuantizationStyle[] Quantizations,
    int[] RegionOfInterestShifts,
    IReadOnlyList<ProgressionChange> Volumes)
{
    /// <summary>Resolves the parameters of a tile from the main header and its tile-part headers.</summary>
    public static TileCodingParameters Resolve(ImageHeader image, HeaderMarkers main, HeaderMarkers tile)
    {
        var codingStyle = tile.CodingStyle ?? main.CodingStyle!;
        int count = image.Components.Count;
        var styles = new ComponentCodingStyle[count];
        var quantizations = new QuantizationStyle[count];
        var shifts = new int[count];
        for (int c = 0; c < count; c++)
        {
            styles[c] = tile.ComponentCodingStyles.GetValueOrDefault(c)
                ?? tile.CodingStyle?.Component
                ?? main.ComponentCodingStyles.GetValueOrDefault(c)
                ?? main.CodingStyle!.Component;
            quantizations[c] = tile.ComponentQuantizations.GetValueOrDefault(c)
                ?? tile.Quantization
                ?? main.ComponentQuantizations.GetValueOrDefault(c)
                ?? main.Quantization!;
            shifts[c] = tile.RegionOfInterestShifts.TryGetValue(c, out int tileShift) ? tileShift : main.RegionOfInterestShifts.GetValueOrDefault(c);
        }

        var volumes = new List<ProgressionChange>(main.ProgressionChanges);
        volumes.AddRange(tile.ProgressionChanges);
        if (volumes.Count == 0)
        {
            volumes.Add(new ProgressionChange(0, 0, codingStyle.LayerCount, int.MaxValue, count, codingStyle.Order));
        }

        return new TileCodingParameters(codingStyle, styles, quantizations, shifts, volumes);
    }
}
