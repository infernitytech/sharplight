namespace Sharplight.Vision;

/// <summary>
/// The result of <see cref="IDepthEstimator.EstimateAsync"/>: one value per pixel, row-major. Maps the engine produces own pooled memory
/// (docs/api/buffers.md, #1514): dispose them (<c>using var depth = …</c>); <see cref="Values"/> is valid until then. A map built from the caller's
/// memory owns nothing.
/// </summary>
/// <param name="Width">Width in pixels.</param>
/// <param name="Height">Height in pixels.</param>
/// <param name="Values">The depth values (relative inverse depth for Depth Anything: larger is nearer), <c>Width · Height</c> entries.</param>
public sealed record DepthMap(int Width, int Height, ReadOnlyMemory<float> Values) : IDisposable
{
    private readonly ReadOnlyMemory<float> _values = Values;
    private readonly ResultBuffers? _buffers;

    /// <summary>Creates a map that owns pooled values: <see cref="Dispose"/> returns them.</summary>
    /// <param name="width">Width in pixels.</param>
    /// <param name="height">Height in pixels.</param>
    /// <param name="values">The <c>width · height</c> values; the map takes them over.</param>
    public DepthMap(int width, int height, PooledBuffer<float> values)
        : this(width, height, (values ?? throw new ArgumentNullException(nameof(values))).Memory)
    {
        _buffers = ResultBuffers.Of(values);
    }

    /// <summary>The depth values, <c>Width · Height</c> entries (borrowed: valid until the map is disposed).</summary>
    /// <exception cref="ObjectDisposedException">The map owns pooled values and was disposed.</exception>
    public ReadOnlyMemory<float> Values
    {
        get
        {
            ResultBuffers.ThrowIfDisposed(_buffers, this);
            return _values;
        }

        init => _values = value;
    }

    /// <summary>The smallest value.</summary>
    public float Min => Values.IsEmpty ? 0 : Reduce(Values.Span, MathF.Min);

    /// <summary>The largest value.</summary>
    public float Max => Values.IsEmpty ? 0 : Reduce(Values.Span, MathF.Max);

    /// <summary>The map scaled to 0..255 (the smallest value to 0, the largest to 255), one byte per pixel, in a buffer rented from <paramref name="pool"/>.</summary>
    /// <param name="pool">The pool (<see langword="null"/>: <see cref="BufferPool.Shared"/>).</param>
    /// <returns>The <c>Width · Height</c> bytes; dispose them.</returns>
    public PooledBuffer<byte> ToGrayscale(BufferPool? pool = null)
    {
        var result = (pool ?? BufferPool.Shared).Rent<byte>(Values.Length);
        ToGrayscale(result.Span);
        return result;
    }

    /// <summary>Writes the map scaled to 0..255 (the smallest value to 0, the largest to 255), one byte per pixel.</summary>
    /// <param name="destination">Receives the <c>Width · Height</c> bytes (at least that long).</param>
    /// <returns>The number of bytes written.</returns>
    /// <exception cref="ArgumentException"><paramref name="destination"/> is too short.</exception>
    public int ToGrayscale(Span<byte> destination)
    {
        ReadOnlySpan<float> values = Values.Span;
        if (destination.Length < values.Length)
        {
            throw new ArgumentException($"Expected room for {values.Length} bytes, got {destination.Length}.", nameof(destination));
        }

        float min = Min;
        float range = Max - min;
        for (int i = 0; i < values.Length; i++)
        {
            destination[i] = range > 0 ? (byte)Math.Clamp((values[i] - min) / range * 255f + 0.5f, 0, 255) : (byte)0;
        }

        return values.Length;
    }

    /// <summary>Returns the pooled values, if the map owns any. Idempotent.</summary>
    public void Dispose() => _buffers?.Dispose();

    private static float Reduce(ReadOnlySpan<float> values, Func<float, float, float> pick)
    {
        float result = values[0];
        for (int i = 1; i < values.Length; i++)
        {
            result = pick(result, values[i]);
        }

        return result;
    }
}
