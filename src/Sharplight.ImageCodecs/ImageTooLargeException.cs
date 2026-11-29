namespace Sharplight.ImageCodecs;

/// <summary>
/// The image header declares more pixels than the caller's limit (<c>maxPixels</c> of <see cref="ImageCodec.Decode(ReadOnlySpan{byte}, long)"/>).
/// Thrown before the pixel buffers are allocated, so a tiny hostile file cannot make the decoder allocate gigabytes.
/// </summary>
public sealed class ImageTooLargeException : Exception
{
    /// <summary>Creates the exception for an image of <paramref name="width"/> x <paramref name="height"/> pixels.</summary>
    /// <param name="format">The format name, for the message.</param>
    /// <param name="width">The declared width.</param>
    /// <param name="height">The declared height.</param>
    /// <param name="maxPixels">The limit that was exceeded.</param>
    public ImageTooLargeException(string format, long width, long height, long maxPixels)
        : base($"{format} image of {width}x{height} pixels exceeds the limit of {maxPixels} pixels")
    {
        Width = width;
        Height = height;
        MaxPixels = maxPixels;
    }

    /// <summary>The declared width in pixels.</summary>
    public long Width { get; }

    /// <summary>The declared height in pixels.</summary>
    public long Height { get; }

    /// <summary>The limit that was exceeded.</summary>
    public long MaxPixels { get; }
}
