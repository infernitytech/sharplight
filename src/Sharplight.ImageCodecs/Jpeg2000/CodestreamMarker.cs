namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>Codestream marker codes (T.800 Table A.2 and the Part 2 / Part 15 markers that are rejected).</summary>
internal static class CodestreamMarker
{
    /// <summary>Start of codestream.</summary>
    public const int StartOfCodestream = 0xFF4F;

    /// <summary>Extended capabilities (Part 15, HTJ2K).</summary>
    public const int Capabilities = 0xFF50;

    /// <summary>Image and tile size.</summary>
    public const int ImageAndTileSize = 0xFF51;

    /// <summary>Coding style default.</summary>
    public const int CodingStyleDefault = 0xFF52;

    /// <summary>Coding style component.</summary>
    public const int CodingStyleComponent = 0xFF53;

    /// <summary>Quantization default.</summary>
    public const int QuantizationDefault = 0xFF5C;

    /// <summary>Quantization component.</summary>
    public const int QuantizationComponent = 0xFF5D;

    /// <summary>Region of interest.</summary>
    public const int RegionOfInterest = 0xFF5E;

    /// <summary>Progression order change.</summary>
    public const int ProgressionOrderChange = 0xFF5F;

    /// <summary>Packed packet headers, main header.</summary>
    public const int PackedPacketHeadersMain = 0xFF60;

    /// <summary>Packed packet headers, tile-part header.</summary>
    public const int PackedPacketHeadersTile = 0xFF61;

    /// <summary>Start of tile-part.</summary>
    public const int StartOfTile = 0xFF90;

    /// <summary>Start of packet.</summary>
    public const int StartOfPacket = 0xFF91;

    /// <summary>End of packet header.</summary>
    public const int EndOfPacketHeader = 0xFF92;

    /// <summary>Start of data.</summary>
    public const int StartOfData = 0xFF93;

    /// <summary>End of codestream.</summary>
    public const int EndOfCodestream = 0xFFD9;

    /// <summary>Part 2 multiple component transformation definition.</summary>
    public const int ComponentTransformation = 0xFF74;

    /// <summary>Part 2 multiple component collection.</summary>
    public const int ComponentCollection = 0xFF75;

    /// <summary>Part 2 multiple component transform ordering.</summary>
    public const int ComponentTransformOrdering = 0xFF77;
}
