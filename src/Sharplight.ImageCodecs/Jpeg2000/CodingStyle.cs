namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>The tile-wide part of a COD marker segment (T.800 A.6.1) plus its component defaults.</summary>
/// <param name="UsesStartOfPacketMarkers">Scod bit 1: packets may be preceded by SOP markers.</param>
/// <param name="UsesEndOfPacketHeaderMarkers">Scod bit 2: packet headers are followed by EPH markers.</param>
/// <param name="Order">The progression order.</param>
/// <param name="LayerCount">Number of quality layers.</param>
/// <param name="MultipleComponentTransform">1 when the RCT / ICT is applied to components 0..2.</param>
/// <param name="Component">The component coding style that applies unless a COC overrides it.</param>
internal sealed record CodingStyle(
    bool UsesStartOfPacketMarkers,
    bool UsesEndOfPacketHeaderMarkers,
    ProgressionOrder Order,
    int LayerCount,
    int MultipleComponentTransform,
    ComponentCodingStyle Component);
