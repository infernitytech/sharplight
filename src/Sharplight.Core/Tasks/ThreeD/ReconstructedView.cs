namespace Sharplight.ThreeD;

/// <summary>
/// One view of a <see cref="SceneReconstructionResult"/>, at the size the model ran at (<see cref="Width"/> x <see cref="Height"/>, after fitting and padding); every
/// map is row-major with one entry (or x, y, z) per pixel. Views the engine produces own pooled maps (docs/api/buffers.md, #1514): disposing the
/// <see cref="SceneReconstructionResult"/> disposes them, and the maps are valid until then.
/// </summary>
/// <param name="Width">The width in pixels.</param>
/// <param name="Height">The height in pixels.</param>
/// <param name="Rgb">The prepared view, r, g, b per pixel.</param>
/// <param name="Depth">The depth along the camera's z axis per pixel (the scene's scale is the model's: VGGT normalizes it to the first view).</param>
/// <param name="DepthConfidence">The depth head's confidence per pixel (≥ 1, higher is surer).</param>
/// <param name="WorldPoints">The point head's world position x, y, z per pixel (OpenCV axes, first camera frame).</param>
/// <param name="PointConfidence">The point head's confidence per pixel (≥ 1).</param>
/// <param name="Camera">The predicted camera.</param>
public sealed record ReconstructedView(int Width, int Height, ReadOnlyMemory<byte> Rgb, ReadOnlyMemory<float> Depth, ReadOnlyMemory<float> DepthConfidence, ReadOnlyMemory<float> WorldPoints, ReadOnlyMemory<float> PointConfidence,
    CameraParameters Camera) : IDisposable
{
    private readonly ReadOnlyMemory<byte> _rgb = Rgb;
    private readonly ReadOnlyMemory<float> _depth = Depth;
    private readonly ReadOnlyMemory<float> _depthConfidence = DepthConfidence;
    private readonly ReadOnlyMemory<float> _worldPoints = WorldPoints;
    private readonly ReadOnlyMemory<float> _pointConfidence = PointConfidence;
    private ResultBuffers? _buffers;

    /// <summary>The prepared view, r, g, b per pixel (borrowed: valid until the view is disposed).</summary>
    /// <exception cref="ObjectDisposedException">The view owns pooled maps and was disposed.</exception>
    public ReadOnlyMemory<byte> Rgb
    {
        get => Guard(_rgb);
        init => _rgb = value;
    }

    /// <summary>The depth along the camera's z axis per pixel (borrowed: valid until the view is disposed).</summary>
    /// <exception cref="ObjectDisposedException">The view owns pooled maps and was disposed.</exception>
    public ReadOnlyMemory<float> Depth
    {
        get => Guard(_depth);
        init => _depth = value;
    }

    /// <summary>The depth head's confidence per pixel (borrowed: valid until the view is disposed).</summary>
    /// <exception cref="ObjectDisposedException">The view owns pooled maps and was disposed.</exception>
    public ReadOnlyMemory<float> DepthConfidence
    {
        get => Guard(_depthConfidence);
        init => _depthConfidence = value;
    }

    /// <summary>The point head's world position x, y, z per pixel (borrowed: valid until the view is disposed).</summary>
    /// <exception cref="ObjectDisposedException">The view owns pooled maps and was disposed.</exception>
    public ReadOnlyMemory<float> WorldPoints
    {
        get => Guard(_worldPoints);
        init => _worldPoints = value;
    }

    /// <summary>The point head's confidence per pixel (borrowed: valid until the view is disposed).</summary>
    /// <exception cref="ObjectDisposedException">The view owns pooled maps and was disposed.</exception>
    public ReadOnlyMemory<float> PointConfidence
    {
        get => Guard(_pointConfidence);
        init => _pointConfidence = value;
    }

    /// <summary>Returns the pooled maps, if the view owns any. Idempotent.</summary>
    public void Dispose() => _buffers?.Dispose();

    /// <summary>Hands pooled buffers behind the maps to the view (producers in the engine).</summary>
    /// <param name="buffers">The buffers.</param>
    internal ReconstructedView Adopt(params ReadOnlySpan<IDisposable?> buffers)
    {
        foreach (var buffer in buffers)
        {
            if (buffer is not null)
            {
                _buffers = ResultBuffers.Add(_buffers, buffer);
            }
        }

        return this;
    }

    private ReadOnlyMemory<T> Guard<T>(ReadOnlyMemory<T> view)
    {
        ResultBuffers.ThrowIfDisposed(_buffers, this);
        return view;
    }
}
