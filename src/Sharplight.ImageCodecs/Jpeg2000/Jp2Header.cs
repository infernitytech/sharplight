namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>The parts of a JP2 file header (T.800 Annex I) that decide how Pillow decodes the image.</summary>
/// <param name="Width">Image width from the ihdr box.</param>
/// <param name="Height">Image height from the ihdr box.</param>
/// <param name="ComponentCount">Number of components from the ihdr box.</param>
/// <param name="BitsPerComponent">The raw ihdr BPC byte (precision - 1, sign in bit 7; 255 = varying).</param>
/// <param name="EnumeratedColorSpace">The EnumCS of the first colr box with method 1, or null.</param>
/// <param name="HasPalette">Whether a pclr box is present.</param>
/// <param name="CodestreamOffset">Offset of the contiguous codestream (jp2c contents) in the file.</param>
/// <param name="CodestreamLength">Length of the contiguous codestream.</param>
internal sealed record Jp2Header(
    int Width,
    int Height,
    int ComponentCount,
    int BitsPerComponent,
    int? EnumeratedColorSpace,
    bool HasPalette,
    int CodestreamOffset,
    int CodestreamLength);
