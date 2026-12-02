namespace Sharplight.Vision;

/// <summary>The result of <see cref="IUniversalSegmenter.SegmentPanopticAsync"/>: a segment id per pixel (row-major, 0 = no segment) and the segments.</summary>
/// <param name="Width">Width of the segment map in pixels.</param>
/// <param name="Height">Height of the segment map in pixels.</param>
/// <param name="SegmentIds">The segment id of every pixel, <c>Width · Height</c> entries; 0 where no segment won.</param>
/// <param name="Segments">The segments in the order the model's queries found them (fused classes list one entry per query, sharing the id).</param>
/// <param name="ClassNames">The class names by index (may be empty).</param>
public sealed record PanopticSegmentation(int Width, int Height, ReadOnlyMemory<int> SegmentIds, IReadOnlyList<PanopticSegment> Segments, IReadOnlyList<string> ClassNames)
{
    /// <summary>The mask of one segment: 255 where the pixel belongs to it, 0 elsewhere (one byte per pixel; a new array the caller owns).</summary>
    /// <param name="segmentId">The segment id (<see cref="PanopticSegment.Id"/>).</param>
    public byte[] Mask(int segmentId)
    {
        ReadOnlySpan<int> ids = SegmentIds.Span;
        var mask = new byte[ids.Length];
        for (int i = 0; i < mask.Length; i++)
        {
            mask[i] = ids[i] == segmentId ? (byte)255 : (byte)0;
        }

        return mask;
    }
}

/// <summary>One segment of a <see cref="PanopticSegmentation"/>.</summary>
/// <param name="Id">The segment id in <see cref="PanopticSegmentation.SegmentIds"/> (from 1).</param>
/// <param name="ClassIndex">The class index in the model's label list.</param>
/// <param name="Label">The class name.</param>
/// <param name="Score">The query's class probability (0 to 1).</param>
/// <param name="WasFused">Whether the class is one of <see cref="PanopticSegmentationOptions.FuseClasses"/> (its queries share one id).</param>
/// <param name="Area">The number of pixels with this id.</param>
public sealed record PanopticSegment(int Id, int ClassIndex, string Label, float Score, bool WasFused, int Area);
