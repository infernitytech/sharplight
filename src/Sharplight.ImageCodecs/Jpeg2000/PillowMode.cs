namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>The Pillow image mode that Pillow's JPEG 2000 plugin derives from the file header.</summary>
internal enum PillowMode
{
    /// <summary>8-bit gray ("L").</summary>
    Gray,

    /// <summary>16-bit gray ("I;16"), converted to "L" by clipping at 255.</summary>
    Gray16,

    /// <summary>Gray with alpha ("LA").</summary>
    GrayAlpha,

    /// <summary>"RGB".</summary>
    Rgb,

    /// <summary>"RGBA".</summary>
    Rgba,

    /// <summary>"CMYK".</summary>
    Cmyk,
}
