namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>Per-component parameters from the SIZ marker segment.</summary>
/// <param name="Precision">Bit depth (1..31).</param>
/// <param name="IsSigned">Whether the samples are signed.</param>
/// <param name="SubsamplingX">Horizontal separation XRsiz on the reference grid.</param>
/// <param name="SubsamplingY">Vertical separation YRsiz on the reference grid.</param>
internal sealed record ImageComponent(int Precision, bool IsSigned, int SubsamplingX, int SubsamplingY);
