namespace Sharplight.Imaging;

/// <summary>
/// An image after <see cref="ImageProcessor.Process"/>: normalized planar floats plus the geometry that maps model coordinates back to the source image.
/// <see cref="ImageProcessor.Process"/> rents the planes from a pool (docs/api/buffers.md, #1514): dispose the result; <see cref="Planes"/> is valid until then.
/// </summary>
/// <param name="Planes">The <c>3 · Width · Height</c> values, channel-major.</param>
/// <param name="Width">Width of the model input in pixels.</param>
/// <param name="Height">Height of the model input in pixels.</param>
/// <param name="SourceWidth">Width of the image that was processed.</param>
/// <param name="SourceHeight">Height of the image that was processed.</param>
/// <param name="ScaleX">Model pixels per source pixel along x (before any crop).</param>
/// <param name="ScaleY">Model pixels per source pixel along y (before any crop).</param>
/// <param name="OffsetX">Left edge of the model input in the scaled image: the crop offset (negative when the image was padded).</param>
/// <param name="OffsetY">Top edge of the model input in the scaled image: the crop offset (negative when the image was padded).</param>
public sealed record ProcessedImage(ReadOnlyMemory<float> Planes, int Width, int Height, int SourceWidth, int SourceHeight, float ScaleX, float ScaleY, int OffsetX, int OffsetY)
    : IDisposable
{
    private readonly ReadOnlyMemory<float> _planes = Planes;
    private readonly ResultBuffers? _buffers;

    /// <summary>Creates a processed image that owns pooled planes: <see cref="Dispose"/> returns them.</summary>
    /// <param name="planes">The <c>3 · width · height</c> values, channel-major; the result takes them over.</param>
    /// <param name="width">Width of the model input in pixels.</param>
    /// <param name="height">Height of the model input in pixels.</param>
    /// <param name="sourceWidth">Width of the image that was processed.</param>
    /// <param name="sourceHeight">Height of the image that was processed.</param>
    /// <param name="scaleX">Model pixels per source pixel along x (before any crop).</param>
    /// <param name="scaleY">Model pixels per source pixel along y (before any crop).</param>
    /// <param name="offsetX">Left edge of the model input in the scaled image.</param>
    /// <param name="offsetY">Top edge of the model input in the scaled image.</param>
    public ProcessedImage(PooledBuffer<float> planes, int width, int height, int sourceWidth, int sourceHeight, float scaleX, float scaleY, int offsetX, int offsetY)
        : this((planes ?? throw new ArgumentNullException(nameof(planes))).Memory, width, height, sourceWidth, sourceHeight, scaleX, scaleY, offsetX, offsetY)
    {
        _buffers = ResultBuffers.Of(planes);
    }

    /// <summary>The <c>3 · Width · Height</c> values, channel-major (borrowed: valid until the image is disposed).</summary>
    /// <exception cref="ObjectDisposedException">The image owns pooled planes and was disposed.</exception>
    public ReadOnlyMemory<float> Planes
    {
        get
        {
            ResultBuffers.ThrowIfDisposed(_buffers, this);
            return _planes;
        }

        init => _planes = value;
    }

    /// <summary>The number of values <see cref="Patchify(int, Span{float})"/> writes for <paramref name="patchSize"/>.</summary>
    /// <param name="patchSize">Side of a patch.</param>
    /// <exception cref="ArgumentException">The patch is larger than the image.</exception>
    public int GetPatchifyLength(int patchSize)
    {
        CheckPatch(patchSize);
        return checked((Width / patchSize) * (Height / patchSize) * 3 * patchSize * patchSize);
    }

    /// <summary>
    /// <see cref="Patchify(int, Span{float})"/> into a buffer rented from <paramref name="pool"/>.
    /// </summary>
    /// <param name="patchSize">Side of a patch.</param>
    /// <param name="pool">The pool (<see langword="null"/>: <see cref="BufferPool.Shared"/>).</param>
    /// <returns>The <c>(⌊Width/p⌋ · ⌊Height/p⌋) · (3·p·p)</c> values; dispose them.</returns>
    /// <exception cref="ArgumentException">The patch is larger than the image.</exception>
    public PooledBuffer<float> Patchify(int patchSize, BufferPool? pool = null)
    {
        var patches = (pool ?? BufferPool.Shared).Rent<float>(GetPatchifyLength(patchSize));
        Patchify(patchSize, patches.Span);
        return patches;
    }

    /// <summary>Returns the pooled planes, if the image owns any. Idempotent.</summary>
    public void Dispose() => _buffers?.Dispose();

    private void CheckPatch(int patchSize)
    {
        // A patch convolution without padding drops the remainder at the right and bottom edge (SigLIP so400m: 384 px with 14 px patches is a 27 x 27 grid).
        if (patchSize <= 0 || Width < patchSize || Height < patchSize)
        {
            throw new ArgumentException($"Patch size {patchSize} does not fit the {Width}x{Height} model input.");
        }
    }

    /// <summary>
    /// Cuts the image into square patches in raster order (patch rows top to bottom, left to right), each flattened channel-major then
    /// row-major: the input of a patch-embedding matrix product (the flattened convolution).
    /// </summary>
    /// <param name="patchSize">Side of a patch; the pixels past the last whole patch of a row or column are dropped.</param>
    /// <param name="destination">Receives the <c>(⌊Width/p⌋ · ⌊Height/p⌋) · (3·p·p)</c> values (<see cref="GetPatchifyLength"/>; at least that long).</param>
    /// <returns>The number of values written.</returns>
    /// <exception cref="ArgumentException">The patch is larger than the image, or <paramref name="destination"/> is too short.</exception>
    public int Patchify(int patchSize, Span<float> destination)
    {
        int length = GetPatchifyLength(patchSize);
        if (destination.Length < length)
        {
            throw new ArgumentException($"Expected room for {length} values, got {destination.Length}.", nameof(destination));
        }

        int gw = Width / patchSize;
        int gh = Height / patchSize;
        int k = 3 * patchSize * patchSize;
        var patches = destination;
        var planes = Planes.Span;
        int plane = Width * Height;
        for (int gy = 0; gy < gh; gy++)
        {
            for (int gx = 0; gx < gw; gx++)
            {
                int o = (gy * gw + gx) * k;
                for (int c = 0; c < 3; c++)
                {
                    for (int y = 0; y < patchSize; y++)
                    {
                        planes.Slice(c * plane + (gy * patchSize + y) * Width + gx * patchSize, patchSize)
                            .CopyTo(patches.Slice(o + (c * patchSize + y) * patchSize, patchSize));
                    }
                }
            }
        }

        return length;
    }
}
