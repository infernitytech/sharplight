namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>One progression order change from a POC marker segment (T.800 A.6.6), or the tile's default progression.</summary>
/// <param name="ResolutionStart">First resolution level (inclusive).</param>
/// <param name="ComponentStart">First component (inclusive).</param>
/// <param name="LayerEnd">Layer end (exclusive).</param>
/// <param name="ResolutionEnd">Resolution level end (exclusive).</param>
/// <param name="ComponentEnd">Component end (exclusive).</param>
/// <param name="Order">The progression order of this volume.</param>
internal sealed record ProgressionChange(
    int ResolutionStart,
    int ComponentStart,
    int LayerEnd,
    int ResolutionEnd,
    int ComponentEnd,
    ProgressionOrder Order);
