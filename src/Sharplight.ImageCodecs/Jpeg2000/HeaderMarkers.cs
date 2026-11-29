namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>The coding, quantization, region-of-interest and progression marker segments of one header (main or tile).</summary>
internal sealed class HeaderMarkers
{
    /// <summary>The COD marker segment, if present.</summary>
    public CodingStyle? CodingStyle { get; set; }

    /// <summary>COC marker segments by component index.</summary>
    public Dictionary<int, ComponentCodingStyle> ComponentCodingStyles { get; } = [];

    /// <summary>The QCD marker segment, if present.</summary>
    public QuantizationStyle? Quantization { get; set; }

    /// <summary>QCC marker segments by component index.</summary>
    public Dictionary<int, QuantizationStyle> ComponentQuantizations { get; } = [];

    /// <summary>RGN region-of-interest shifts by component index.</summary>
    public Dictionary<int, int> RegionOfInterestShifts { get; } = [];

    /// <summary>POC progression order changes in signalled order.</summary>
    public List<ProgressionChange> ProgressionChanges { get; } = [];
}
