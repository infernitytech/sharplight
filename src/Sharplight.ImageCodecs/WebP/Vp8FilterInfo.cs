namespace Sharplight.ImageCodecs.WebP;

/// <summary>Loop-filter parameters of one macroblock.</summary>
/// <param name="Limit">Edge limit <c>2 * level + interior</c>; 0 disables filtering of the macroblock.</param>
/// <param name="InteriorLimit">Interior limit.</param>
/// <param name="FilterInner">Whether the inner (sub-block) edges are filtered too.</param>
/// <param name="HighEdgeVarianceThreshold">High edge variance threshold.</param>
internal readonly record struct Vp8FilterInfo(int Limit, int InteriorLimit, bool FilterInner, int HighEdgeVarianceThreshold);
