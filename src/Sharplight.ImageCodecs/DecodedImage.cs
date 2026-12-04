using System.Runtime.InteropServices;

namespace Sharplight.ImageCodecs;

/// <summary>A decoded 8-bit image.</summary>
/// <param name="Width">Width in pixels.</param>
/// <param name="Height">Height in pixels.</param>
/// <param name="Channels">1 (grayscale) or 3 (RGB).</param>
/// <param name="Pixels">Interleaved row-major HWC samples, <c>Width * Height * Channels</c> bytes.</param>
/// <param name="Owner">The pooled buffer behind <paramref name="Pixels"/> when the decoder rented it (#1514), otherwise null (a plain array).</param>
internal sealed record DecodedImage(int Width, int Height, int Channels, ReadOnlyMemory<byte> Pixels, PooledBuffer<byte>? Owner = null)
{
    /// <summary>Creates an image over pooled pixels.</summary>
    public DecodedImage(int width, int height, int channels, PooledBuffer<byte> owner)
        : this(width, height, channels, owner.Memory, owner)
    {
    }

    /// <summary>
    /// The pixels as an owner for a public result: the pooled buffer itself, a plain array wrapped without a copy, or (a slice) a pooled copy.
    /// </summary>
    public PooledBuffer<byte> TakePixels()
    {
        if (Owner is not null)
        {
            return Owner;
        }

        return MemoryMarshal.TryGetArray(Pixels, out ArraySegment<byte> segment) && segment.Offset == 0 && segment.Count == segment.Array!.Length
            ? PooledBuffer<byte>.FromArray(segment.Array)
            : BufferPool.Shared.RentCopy(Pixels.Span);
    }
}
