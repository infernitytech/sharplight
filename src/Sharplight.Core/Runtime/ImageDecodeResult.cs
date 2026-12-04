namespace Sharplight.Runtime;

/// <summary>
/// An image decoded by an <see cref="IImageDecoder"/>. Decoders rent the pixels from a pool (docs/api/buffers.md, #1514): the caller disposes the
/// result, and <see cref="Pixels"/> is valid until then. A result built from the caller's memory owns nothing.
/// </summary>
/// <param name="Width">Width in pixels.</param>
/// <param name="Height">Height in pixels.</param>
/// <param name="Channels">1 (grayscale) or 3 (RGB / BGR).</param>
/// <param name="Pixels">Interleaved row-major HWC samples, <c>Width * Height * Channels</c> bytes.</param>
public sealed record ImageDecodeResult(int Width, int Height, int Channels, ReadOnlyMemory<byte> Pixels) : IDisposable
{
    private readonly ReadOnlyMemory<byte> _pixels = Pixels;
    private readonly ResultBuffers? _buffers;

    /// <summary>Creates a result that owns pooled pixels: <see cref="Dispose"/> returns them.</summary>
    /// <param name="width">Width in pixels.</param>
    /// <param name="height">Height in pixels.</param>
    /// <param name="channels">1 (grayscale) or 3 (RGB / BGR).</param>
    /// <param name="pixels">The <c>width * height * channels</c> samples; the result takes them over.</param>
    public ImageDecodeResult(int width, int height, int channels, PooledBuffer<byte> pixels)
        : this(width, height, channels, (pixels ?? throw new ArgumentNullException(nameof(pixels))).Memory)
    {
        _buffers = ResultBuffers.Of(pixels);
    }

    /// <summary>Interleaved row-major HWC samples, <c>Width * Height * Channels</c> bytes (borrowed: valid until the result is disposed).</summary>
    /// <exception cref="ObjectDisposedException">The result owns pooled pixels and was disposed.</exception>
    public ReadOnlyMemory<byte> Pixels
    {
        get
        {
            ResultBuffers.ThrowIfDisposed(_buffers, this);
            return _pixels;
        }

        init => _pixels = value;
    }

    /// <summary>
    /// Hands the pixels over as an owner (no copy when the result owns pooled pixels; a pooled copy otherwise) and leaves this result empty:
    /// for wrapping them into another owner (an <c>RgbImage</c>) without copying.
    /// </summary>
    /// <param name="pool">The pool for the copy when the result does not own pooled pixels (<see langword="null"/>: <see cref="BufferPool.Shared"/>).</param>
    /// <returns>The pixels; the caller owns them.</returns>
    internal PooledBuffer<byte> DetachPixels(BufferPool? pool = null)
    {
        ResultBuffers.ThrowIfDisposed(_buffers, this);
        var owned = _buffers?.Detach<PooledBuffer<byte>>();
        return owned ?? (pool ?? BufferPool.Shared).RentCopy(_pixels.Span);
    }

    /// <summary>Returns the pooled pixels, if the result owns any. Idempotent.</summary>
    public void Dispose() => _buffers?.Dispose();
}
