namespace Sharplight.Vision;

/// <summary>One segment of a <see cref="PanopticSegmentationResult"/>.</summary>
/// <param name="Id">The segment id in <see cref="PanopticSegmentationResult.SegmentIds"/> (from 1).</param>
/// <param name="ClassIndex">The class index in the model's label list.</param>
/// <param name="Label">The class name.</param>
/// <param name="Score">The query's class probability (0 to 1).</param>
/// <param name="WasFused">Whether the class is one of <see cref="PanopticSegmentationOptions.FuseClasses"/> (its queries share one id).</param>
/// <param name="Area">The number of pixels with this id.</param>
public sealed record PanopticSegment(int Id, int ClassIndex, string Label, float Score, bool WasFused, int Area);
