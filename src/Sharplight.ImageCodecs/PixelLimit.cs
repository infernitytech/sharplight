namespace Sharplight.ImageCodecs;

/// <summary>The header-time pixel check every decoder runs before it allocates image-sized buffers.</summary>
internal static class PixelLimit
{
    /// <summary>No limit (the decoders' own size checks still apply).</summary>
    public const long None = long.MaxValue;

    /// <summary>Throws <see cref="ImageTooLargeException"/> when <paramref name="width"/> · <paramref name="height"/> exceeds <paramref name="maxPixels"/>.</summary>
    public static void Check(string format, long width, long height, long maxPixels)
    {
        if (width > 0 && height > 0 && (width > maxPixels / height || width * height > maxPixels))
        {
            throw new ImageTooLargeException(format, width, height, maxPixels);
        }
    }
}
