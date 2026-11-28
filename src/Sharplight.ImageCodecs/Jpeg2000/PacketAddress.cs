namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>Identifies one packet of a tile.</summary>
/// <param name="Layer">Quality layer index.</param>
/// <param name="Resolution">Resolution level index.</param>
/// <param name="Component">Component index.</param>
/// <param name="Precinct">Precinct index within the resolution level (raster order).</param>
internal readonly record struct PacketAddress(int Layer, int Resolution, int Component, int Precinct);
