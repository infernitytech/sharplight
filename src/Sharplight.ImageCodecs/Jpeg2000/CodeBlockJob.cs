namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>One code-block to tier-1 decode and where its coefficients go in the tile-component plane.</summary>
/// <param name="Component">Index of the tile-component.</param>
/// <param name="Block">The code-block.</param>
/// <param name="Orientation">The sub-band orientation (0 = LL, 1 = HL, 2 = LH, 3 = HH).</param>
/// <param name="Origin">Plane index of the block's top-left sample.</param>
/// <param name="HalfStep">Half the sub-band's quantization step (9/7 dequantization).</param>
internal readonly record struct CodeBlockJob(int Component, CodeBlock Block, int Orientation, int Origin, float HalfStep);
