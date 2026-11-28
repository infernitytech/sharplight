namespace Sharplight.ImageCodecs.WebP;

/// <summary>VP8L image transforms, by their 2-bit code (RFC 9649 section 4).</summary>
internal enum Vp8LTransformType
{
    /// <summary>Spatial prediction with 14 per-block predictors.</summary>
    Predictor = 0,

    /// <summary>Per-block green-to-red, green-to-blue and red-to-blue decorrelation.</summary>
    CrossColor = 1,

    /// <summary>Green subtracted from red and blue.</summary>
    SubtractGreen = 2,

    /// <summary>Palette indices, possibly several per pixel.</summary>
    ColorIndexing = 3,
}
