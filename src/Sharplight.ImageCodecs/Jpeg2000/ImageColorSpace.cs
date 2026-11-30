namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>The colour space OpenJPEG reports for the image (from the JP2 colr box, or guessed the way Pillow does).</summary>
internal enum ImageColorSpace
{
    /// <summary>Not signalled.</summary>
    Unknown,

    /// <summary>sRGB (EnumCS 16).</summary>
    Srgb,

    /// <summary>Greyscale (EnumCS 17).</summary>
    Gray,

    /// <summary>sYCC (EnumCS 18).</summary>
    Sycc,

    /// <summary>e-sYCC (EnumCS 24).</summary>
    Eycc,

    /// <summary>CMYK (EnumCS 12).</summary>
    Cmyk,
}
