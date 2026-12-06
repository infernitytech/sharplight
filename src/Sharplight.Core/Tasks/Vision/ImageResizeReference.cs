namespace Sharplight.Vision;

/// <summary>
/// The library whose antialiased 8-bit image resize is reproduced bit for bit: the fixed-point arithmetic and the order of the two separable passes
/// (both round and clamp to 8 bits, so either shows next to sharp edges).
/// </summary>
public enum ImageResizeReference
{
    /// <summary>
    /// Pillow 11 and later (<c>Image.resize</c>, so Hugging Face's slow image processors and torchvision transforms on PIL images): coefficients with
    /// 22 fraction bits; the vertical pass runs first when the height shrinks by more than twice as many pixels as the width, the horizontal one
    /// otherwise.
    /// </summary>
    Pillow,

    /// <summary>Pillow before 11: Pillow's arithmetic with the horizontal pass always first.</summary>
    PillowHorizontalFirst,

    /// <summary>
    /// torchvision / PyTorch's antialiased resize of uint8 tensors on the CPU (Hugging Face's fast image processors and video processors,
    /// qwen-vl-utils): int16 coefficients with a fraction-bit count picked per axis, the horizontal pass first. Bilinear and bicubic (torchvision has
    /// no Lanczos for tensors; Lanczos takes the same arithmetic, as Pillow-SIMD does).
    /// </summary>
    Torchvision,
}
