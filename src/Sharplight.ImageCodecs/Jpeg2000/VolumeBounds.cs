namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>The clamped ranges of one progression volume.</summary>
/// <param name="ResolutionStart">First resolution level.</param>
/// <param name="ResolutionEnd">Resolution level end (exclusive).</param>
/// <param name="ComponentStart">First component.</param>
/// <param name="ComponentEnd">Component end (exclusive).</param>
/// <param name="LayerEnd">Layer end (exclusive); every volume starts at layer 0, earlier packets are skipped.</param>
internal readonly record struct VolumeBounds(int ResolutionStart, int ResolutionEnd, int ComponentStart, int ComponentEnd, int LayerEnd);
