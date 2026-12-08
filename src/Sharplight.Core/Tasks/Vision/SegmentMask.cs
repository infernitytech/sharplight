namespace Sharplight.Vision;

/// <summary>
/// One candidate mask of an <see cref="ImageSegmentationResult"/>, at the size of the segmented image. Masks the engine produces own pooled pixels
/// (docs/api/buffers.md, #1514): the result that holds them disposes them, or dispose a mask you keep on its own; <see cref="Pixels"/> is valid
/// until then.
/// </summary>
public sealed class SegmentMask : IDisposable
{
    private readonly ReadOnlyMemory<bool> _pixels;
    private readonly ResultBuffers? _buffers;

    /// <summary>Creates a mask over the caller's memory.</summary>
    /// <param name="width">Width in pixels.</param>
    /// <param name="height">Height in pixels.</param>
    /// <param name="pixels">One entry per pixel (row-major), <see langword="true"/> inside the object.</param>
    /// <param name="score">The model's predicted IoU of the mask.</param>
    public SegmentMask(int width, int height, ReadOnlyMemory<bool> pixels, float score)
    {
        Width = width;
        Height = height;
        _pixels = pixels;
        Score = score;
        Area = pixels.Span.Count(true);
    }

    /// <summary>Creates a mask that owns pooled pixels: <see cref="Dispose"/> returns them.</summary>
    /// <param name="width">Width in pixels.</param>
    /// <param name="height">Height in pixels.</param>
    /// <param name="pixels">One entry per pixel (row-major), <see langword="true"/> inside the object; the mask takes them over.</param>
    /// <param name="score">The model's predicted IoU of the mask.</param>
    public SegmentMask(int width, int height, PooledBuffer<bool> pixels, float score)
        : this(width, height, (pixels ?? throw new ArgumentNullException(nameof(pixels))).Memory, score)
    {
        _buffers = ResultBuffers.Of(pixels);
    }

    /// <summary>Width in pixels.</summary>
    public int Width { get; }

    /// <summary>Height in pixels.</summary>
    public int Height { get; }

    /// <summary>One entry per pixel (row-major), <see langword="true"/> inside the object (borrowed: valid until the mask is disposed).</summary>
    /// <exception cref="ObjectDisposedException">The mask owns pooled pixels and was disposed.</exception>
    public ReadOnlyMemory<bool> Pixels
    {
        get
        {
            ResultBuffers.ThrowIfDisposed(_buffers, this);
            return _pixels;
        }
    }

    /// <summary>The model's predicted IoU of the mask (0 to 1).</summary>
    public float Score { get; }

    /// <summary>The number of pixels inside the object.</summary>
    public int Area { get; }

    /// <summary>Returns the pooled pixels, if the mask owns any. Idempotent.</summary>
    public void Dispose() => _buffers?.Dispose();
}
