namespace Sharplight.ImageCodecs;

/// <summary>The channel layout <see cref="ImageCodec.DecodeSamples(ReadOnlySpan{byte}, ImagePixelFormat, long)"/> returns.</summary>
internal enum ImagePixelFormat
{
    /// <summary>Three channels, red first (a gray image is replicated into all three).</summary>
    Rgb,

    /// <summary>Three channels, blue first.</summary>
    Bgr,

    /// <summary>One channel; color images are converted with ITU-R 601-2 luma in Pillow's fixed point (<c>convert("L")</c>).</summary>
    Grayscale,
}
