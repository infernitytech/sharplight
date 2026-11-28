namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>A parsed JPEG 2000 codestream: the main header and the tiles with their packet data.</summary>
/// <param name="Image">The SIZ parameters.</param>
/// <param name="Main">The main-header coding markers.</param>
/// <param name="Tiles">The tiles present in the codestream, in order of their first tile-part.</param>
internal sealed record Codestream(ImageHeader Image, HeaderMarkers Main, IReadOnlyList<TileData> Tiles);
