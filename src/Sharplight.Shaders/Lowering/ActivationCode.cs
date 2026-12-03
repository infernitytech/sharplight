namespace Sharplight.Shaders.Lowering;

/// <summary>Encoding of the activation copies the tensor-core matmul kernels read (shared by the matmuls reading the same rows).</summary>
internal enum ActivationCode
{
    /// <summary>q8_1: per row K int8 codes, then K / 32 (d, d * sum) float pairs (<c>quantize_q8_1</c>, int8 kernels).</summary>
    Q8_1,

    /// <summary>Per row K E4M3 codes, then K / 128 f32 scales (<c>quantize_fp8</c>, the fp8 tensor-core GEMM).</summary>
    Fp8,

    /// <summary>Dense f16 rows of K values (<c>to_f16</c>, the f16 tensor-core GEMMs).</summary>
    F16,

    /// <summary>
    /// Per row K f16 hi parts, K f16 lo parts and the f32 inverse of the row's power-of-two scale, 4K + 16 bytes
    /// (<c>split_rows</c>, the split-f16 GEMM).
    /// </summary>
    SplitF16,

    /// <summary>
    /// Per row K f16 hi parts and the f32 inverse of the row's power-of-two scale, 2K + 16 bytes (<c>split_rows</c> with
    /// SPLIT_PARTS 1, the single-product GEMM of fast matrix precision).
    /// </summary>
    ScaledF16,

    /// <summary>
    /// <see cref="SplitF16"/> with one power-of-two scale per 32-value block instead of one per row: per row K f16 hi parts, K f16 lo
    /// parts, then K / 32 f32 inverse block scales padded to 16 bytes (<c>SPLIT_BLOCK_ROW_BYTES</c> in common.slang). Written by the
    /// producing split-f16 GEMM's store (<c>Y_SPLIT</c>) or <c>split_blocks</c>, read by gemm_cm2 with <c>X_BLOCKS</c> (#429).
    /// </summary>
    SplitF16Blocks,

    /// <summary>
    /// <see cref="ScaledF16"/> with one power-of-two scale per 32-value block (fast matrix precision, #835): per row K f16 hi parts, then
    /// K / 32 f32 inverse block scales padded to 16 bytes (<c>SCALED_BLOCK_ROW_BYTES</c> in common.slang). Written by the producing
    /// single-product GEMM's store (<c>Y_SPLIT</c> with <c>Y_SPLIT_PARTS</c> 1) or <c>split_blocks</c> with <c>SPLIT_PARTS</c> 1, read by
    /// gemm_cm2 with <c>SPLIT_PARTS</c> 1 and <c>X_BLOCKS</c>.
    /// </summary>
    ScaledF16Blocks,

    /// <summary>
    /// Groups of 128 rows, each holding its rows' K / 2 E2M1 code bytes, its scale plane (for each 128 values of K a 1 KB block of the rows'
    /// 8 E4M3 scales, one per 16 values) and the rows' f32 global scales (<c>quantize_fp4.cu</c>, the FP4 GEMM <c>gemm_fp4_native.cu</c>).
    /// </summary>
    Fp4,
}
