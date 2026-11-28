namespace Sharplight.ImageCodecs.WebP;

/// <summary>A VP8L transform read from the bitstream.</summary>
/// <param name="Type">Transform kind.</param>
/// <param name="Width">Image width the transform outputs (before any later-read color indexing narrowed it).</param>
/// <param name="Bits">Block size bits (predictor, cross color) or pixel bundling bits (color indexing).</param>
/// <param name="Data">Block sub-image (predictor, cross color) or palette expanded to 2^(8 >> bits) entries (color indexing).</param>
internal sealed record Vp8LTransform(Vp8LTransformType Type, int Width, int Bits, uint[] Data);
