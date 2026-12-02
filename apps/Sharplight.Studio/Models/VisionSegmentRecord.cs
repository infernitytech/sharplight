namespace Sharplight.Studio.Models;

/// <summary>One panoptic segment of a stored vision result.</summary>
/// <param name="Id">The segment id (from 1).</param>
/// <param name="ClassIndex">The class index.</param>
/// <param name="Label">The class name.</param>
/// <param name="Score">The model's class probability of the segment.</param>
/// <param name="Area">The segment's share of the image (0 to 1).</param>
internal sealed record VisionSegmentRecord(int Id, int ClassIndex, string Label, float Score, float Area);
