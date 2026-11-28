namespace Sharplight.ImageCodecs.WebP;

/// <summary>Dequantization factors of one VP8 segment.</summary>
/// <param name="Y1Dc">DC factor of luma blocks.</param>
/// <param name="Y1Ac">AC factor of luma blocks.</param>
/// <param name="Y2Dc">DC factor of the second-order (WHT) luma block.</param>
/// <param name="Y2Ac">AC factor of the second-order luma block.</param>
/// <param name="UvDc">DC factor of chroma blocks.</param>
/// <param name="UvAc">AC factor of chroma blocks.</param>
internal readonly record struct Vp8QuantMatrix(int Y1Dc, int Y1Ac, int Y2Dc, int Y2Ac, int UvDc, int UvAc);
