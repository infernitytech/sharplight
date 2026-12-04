namespace Sharplight.Vision;

/// <summary>
/// The result of <see cref="IUniversalSegmenter.SegmentPanopticAsync"/>: a segment id per pixel (row-major, 0 = no segment) and the segments. Results
/// the engine produces own a pooled map (docs/api/buffers.md, #1514): dispose them; <see cref="SegmentIds"/> is valid until then.
/// </summary>
/// <param name="Width">Width of the segment map in pixels.</param>
/// <param name="Height">Height of the segment map in pixels.</param>
/// <param name="SegmentIds">The segment id of every pixel, <c>Width · Height</c> entries; 0 where no segment won.</param>
/// <param name="Segments">The segments in the order the model's queries found them (fused classes list one entry per query, sharing the id).</param>
/// <param name="ClassNames">The class names by index (may be empty).</param>
public sealed record PanopticSegmentationResult(int Width, int Height, ReadOnlyMemory<int> SegmentIds, IReadOnlyList<PanopticSegment> Segments, IReadOnlyList<string> ClassNames)
    : IDisposable
{
    private readonly ReadOnlyMemory<int> _segmentIds = SegmentIds;
    private readonly ResultBuffers? _buffers;

    /// <summary>Creates a result that owns a pooled segment map: <see cref="Dispose"/> returns it.</summary>
    /// <param name="width">Width of the segment map in pixels.</param>
    /// <param name="height">Height of the segment map in pixels.</param>
    /// <param name="segmentIds">The segment id of every pixel; the result takes it over.</param>
    /// <param name="segments">The segments.</param>
    /// <param name="classNames">The class names by index (may be empty).</param>
    public PanopticSegmentationResult(int width, int height, PooledBuffer<int> segmentIds, IReadOnlyList<PanopticSegment> segments, IReadOnlyList<string> classNames)
        : this(width, height, (segmentIds ?? throw new ArgumentNullException(nameof(segmentIds))).Memory, segments, classNames)
    {
        _buffers = ResultBuffers.Of(segmentIds);
    }

    /// <summary>The segment id of every pixel, <c>Width · Height</c> entries; 0 where no segment won (borrowed: valid until the result is disposed).</summary>
    /// <exception cref="ObjectDisposedException">The result owns a pooled map and was disposed.</exception>
    public ReadOnlyMemory<int> SegmentIds
    {
        get
        {
            ResultBuffers.ThrowIfDisposed(_buffers, this);
            return _segmentIds;
        }

        init => _segmentIds = value;
    }

    /// <summary>The mask of one segment: 255 where the pixel belongs to it, 0 elsewhere (one byte per pixel), in a buffer rented from <paramref name="pool"/>.</summary>
    /// <param name="segmentId">The segment id (<see cref="PanopticSegment.Id"/>).</param>
    /// <param name="pool">The pool (<see langword="null"/>: <see cref="BufferPool.Shared"/>).</param>
    /// <returns>The <c>Width · Height</c> bytes; dispose them.</returns>
    public PooledBuffer<byte> Mask(int segmentId, BufferPool? pool = null)
    {
        var mask = (pool ?? BufferPool.Shared).Rent<byte>(SegmentIds.Length);
        Mask(segmentId, mask.Span);
        return mask;
    }

    /// <summary>Writes the mask of one segment: 255 where the pixel belongs to it, 0 elsewhere (one byte per pixel).</summary>
    /// <param name="segmentId">The segment id (<see cref="PanopticSegment.Id"/>).</param>
    /// <param name="destination">Receives the <c>Width · Height</c> bytes (at least that long).</param>
    /// <returns>The number of bytes written.</returns>
    /// <exception cref="ArgumentException"><paramref name="destination"/> is too short.</exception>
    public int Mask(int segmentId, Span<byte> destination) => SegmentMaps.Mask(SegmentIds.Span, segmentId, destination);

    /// <summary>Returns the pooled map, if the result owns one. Idempotent.</summary>
    public void Dispose() => _buffers?.Dispose();
}
