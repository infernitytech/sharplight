namespace Sharplight.Vision;

/// <summary>The result of <see cref="IUniversalSegmenter.SegmentPanopticAsync"/>: a segment id per pixel (row-major, 0 = no segment) and the segments.</summary>
/// <param name="Width">Width of the segment map in pixels.</param>
/// <param name="Height">Height of the segment map in pixels.</param>
/// <param name="SegmentIds">The segment id of every pixel, <c>Width · Height</c> entries; 0 where no segment won.</param>
/// <param name="Segments">The segments in the order the model's queries found them (fused classes list one entry per query, sharing the id).</param>
/// <param name="ClassNames">The class names by index (may be empty).</param>
public sealed record PanopticSegmentationResult(int Width, int Height, ReadOnlyMemory<int> SegmentIds, IReadOnlyList<PanopticSegment> Segments, IReadOnlyList<string> ClassNames)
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
