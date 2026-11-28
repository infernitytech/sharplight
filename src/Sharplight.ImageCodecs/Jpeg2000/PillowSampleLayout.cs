namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>How Pillow's unpacker turns OpenJPEG's tile buffer into pixel values (all unpackers reduce to these three).</summary>
internal enum PillowSampleLayout
{
    /// <summary>Component 0 shifted to 8 bits (j2ku_gray_l, j2ku_graya_la, j2ku_gray_rgb).</summary>
    Gray,

    /// <summary>Component 0 shifted to 16 bits, then clipped to 255 by convert("L") (j2ku_gray_i).</summary>
    Gray16,

    /// <summary>Components 0..2 shifted to 8 bits with per-component subsampling (j2ku_srgb_rgb, j2ku_srgba_rgba).</summary>
    Color,
}
