namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>The reconstructed samples of one tile, clamped to each component's range.</summary>
/// <param name="X0">Left edge of the tile on the reference grid.</param>
/// <param name="Y0">Top edge of the tile on the reference grid.</param>
/// <param name="X1">Right edge (exclusive).</param>
/// <param name="Y1">Bottom edge (exclusive).</param>
/// <param name="Components">The tile-components (their sizes).</param>
/// <param name="Samples">Per component, row-major samples of the tile-component.</param>
internal sealed record DecodedTile(int X0, int Y0, int X1, int Y1, TileComponent[] Components, int[][] Samples);
