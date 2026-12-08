namespace Sharplight.Vision;

/// <summary>
/// A decoded image: 8-bit interleaved RGB (row-major, 3 bytes per pixel), used for image inputs and outputs of the task layer. File decoding is
/// the host's job. <see cref="FromPlanar"/> / <see cref="ToPlanar"/> convert to and from the planar float tensors image models consume and
/// produce (<c>[3, height, width]</c>, channel-major), e.g. a VAE decoder's output in [-1, 1] or a VAE encoder's input.
/// <para>
/// Images the engine produces (generation, decoding, upscaling, enhancement, <see cref="FromPlanar"/>) own pooled pixels (docs/api/buffers.md,
/// #1514): dispose them (<c>using var image = …</c>) to return the pixels to the pool; <see cref="Rgb"/> is a view that is valid until then and
/// throws afterwards. Disposing an image built from the caller's memory does nothing. A <c>with</c> copy shares the pixels (and their owner).
/// </para>
/// </summary>
/// <param name="Width">Width in pixels (positive).</param>
/// <param name="Height">Height in pixels (positive).</param>
/// <param name="Rgb">Pixel bytes, exactly <c>3 · Width · Height</c> long; an array converts without a copy and is not modified.</param>
public sealed record RgbImage(int Width, int Height, ReadOnlyMemory<byte> Rgb) : IDisposable
{
    private readonly ReadOnlyMemory<byte> _rgb = Rgb;
    private readonly ResultBuffers? _buffers;

    /// <summary>Creates an image that owns pooled pixels: <see cref="Dispose"/> returns them.</summary>
    /// <param name="width">Width in pixels (positive).</param>
    /// <param name="height">Height in pixels (positive).</param>
    /// <param name="rgb">The pixels, exactly <c>3 · width · height</c> bytes; the image takes them over.</param>
    public RgbImage(int width, int height, PooledBuffer<byte> rgb)
        : this(width, height, (rgb ?? throw new ArgumentNullException(nameof(rgb))).Memory)
    {
        _buffers = ResultBuffers.Of(rgb);
    }

    /// <summary>
    /// Pixel bytes, exactly <c>3 · Width · Height</c> long (borrowed: valid until the image is disposed).
    /// </summary>
    /// <exception cref="ObjectDisposedException">The image owns pooled pixels and was disposed.</exception>
    public ReadOnlyMemory<byte> Rgb
    {
        get
        {
            ResultBuffers.ThrowIfDisposed(_buffers, this);
            return _rgb;
        }

        init => _rgb = value;
    }

    /// <summary>Whether the image owns pooled pixels (it was produced by the engine or built from a <see cref="PooledBuffer{T}"/>).</summary>
    public bool OwnsPixels => _buffers is not null;

    /// <summary>Returns the pooled pixels, if the image owns any. Idempotent.</summary>
    public void Dispose() => _buffers?.Dispose();

    /// <summary>Converts a planar RGB tensor to an image, mapping <paramref name="low"/>..<paramref name="high"/> to 0..255 (clamped, rounded).</summary>
    /// <param name="planes">The <c>3 · height · width</c> values, channel-major.</param>
    /// <param name="width">Width in pixels (positive).</param>
    /// <param name="height">Height in pixels (positive).</param>
    /// <param name="low">The value that maps to 0.</param>
    /// <param name="high">The value that maps to 255.</param>
    /// <param name="pool">The pool to rent the pixels from (<see langword="null"/>: <see cref="BufferPool.Shared"/>).</param>
    /// <returns>An image that owns pooled pixels; dispose it.</returns>
    /// <exception cref="ArgumentException">The size is not positive or the tensor has the wrong length.</exception>
    public static RgbImage FromPlanar(ReadOnlySpan<float> planes, int width, int height, float low = -1f, float high = 1f, BufferPool? pool = null)
    {
        int pixels = CheckPlanarSize(planes.Length, width, height);
        var buffer = (pool ?? BufferPool.Shared).Rent<byte>(pixels * 3);
        var rgb = buffer.Span;
        float scale = 255f / (high - low);
        for (int channel = 0; channel < 3; channel++)
        {
            var plane = planes.Slice(channel * pixels, pixels);
            for (int i = 0; i < pixels; i++)
            {
                rgb[i * 3 + channel] = (byte)Math.Clamp(MathF.Round((plane[i] - low) * scale), 0f, 255f);
            }
        }

        return new RgbImage(width, height, buffer);
    }

    /// <summary>Converts this image to a planar RGB tensor, mapping 0..255 to <paramref name="low"/>..<paramref name="high"/>.</summary>
    /// <param name="planes">Receives the <c>3 · height · width</c> values, channel-major.</param>
    /// <param name="low">The value 0 maps to.</param>
    /// <param name="high">The value 255 maps to.</param>
    /// <exception cref="ArgumentException">The image is invalid or <paramref name="planes"/> has the wrong length.</exception>
    public void ToPlanar(Span<float> planes, float low = -1f, float high = 1f)
    {
        Validate();
        int pixels = CheckPlanarSize(planes.Length, Width, Height);
        float scale = (high - low) / 255f;
        var rgb = Rgb.Span;
        for (int channel = 0; channel < 3; channel++)
        {
            var plane = planes.Slice(channel * pixels, pixels);
            for (int i = 0; i < pixels; i++)
            {
                plane[i] = low + rgb[i * 3 + channel] * scale;
            }
        }
    }

    internal void Validate()
    {
        if (Width <= 0 || Height <= 0)
        {
            throw new ArgumentException("Image has no pixels.");
        }

        if (Rgb.Length != 3L * Width * Height)
        {
            throw new ArgumentException($"Expected {3L * Width * Height} RGB bytes for {Width}x{Height}, got {Rgb.Length}.");
        }
    }

    private static int CheckPlanarSize(int length, int width, int height)
    {
        if (width <= 0 || height <= 0)
        {
            throw new ArgumentException($"Image size {width}x{height} has no pixels.");
        }

        long pixels = (long)width * height;
        if (length != 3 * pixels)
        {
            throw new ArgumentException($"Expected {3 * pixels} planar values for {width}x{height}, got {length}.");
        }

        return (int)pixels;
    }
}
