namespace Sharplight.Cpu;

/// <summary>What a packed <see cref="IntGemm"/> weight chunk holds after its codes (#343).</summary>
internal enum IntGemmChunkLayout
{
    /// <summary>A float multiplier and offset per group and column: <c>y += a · dx · sum(u · q) + b · groupSum</c>.</summary>
    Offsets,

    /// <summary>
    /// Multipliers only (the offsets are all zero): <c>sdot</c> chunks of symmetric formats store their codes centered (u - c, the
    /// format's zero point), so the tile skips the offset term.
    /// </summary>
    NoOffsets,

    /// <summary>
    /// Q6_K on <c>sdot</c>: centered codes (u - 32), the int8 sub-block scales as int32 per 16 values and column, and the super-block
    /// scale d per 32 values and column in the multiplier slots. The tile sums <c>sc · sum((u - 32) · q)</c> over both halves of 32
    /// values in int32 and converts once per 32 (instead of a float epilogue per 16).
    /// </summary>
    SubScales,
}
