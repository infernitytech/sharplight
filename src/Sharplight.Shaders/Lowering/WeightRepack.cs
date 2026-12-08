namespace Sharplight.Shaders.Lowering;

/// <summary>
/// Device-friendly weight layouts the lowering may choose (same byte size as the source format, except <see cref="Nvfp4GsPlanar"/> and
/// <see cref="Q4zG32Compact"/>: <see cref="WeightRepacker.RepackedRowBytes"/>).
/// </summary>
internal enum WeightRepack
{
    /// <summary>No repacking: the weight is used in its stored layout.</summary>
    None,
    /// <summary>
    /// Q8_0 rows → [K/32 f16 scales][K int8 quants]: quants become 8-byte aligned so kernels use wide loads.
    /// Requires K % 64 == 0 (quants 4-byte aligned; 8 / 16 at K % 128 / 256). Kernels see the type <see cref="ShaderTypes.Q8_0R"/>.
    /// </summary>
    Q8_0Split,
    /// <summary>
    /// MXFP4 rows in groups of 16 → [16 rows of K/2 code bytes][K/32 blocks of 16 E8M0 scale bytes, one per row]: every
    /// row's codes start 16-byte aligned, so kernels read one 16-byte word per 32-value block instead of unaligned 17-byte
    /// blocks, and the scales of one block are adjacent across the 16 rows (one memory sector for a tile's rows). The
    /// repacked unit is the 16-row group (<see cref="WeightRepacker.RowBytes"/>); requires a row count divisible by 16 per
    /// matrix. Kernels see the type <see cref="ShaderTypes.MXFP4R"/>.
    /// </summary>
    Mxfp4Split,
    /// <summary>
    /// Block-scaled FP8 rows (blocks of { f32 scale; B codes }, B = 32) → [K codes][K/B f32 scales]: the codes of every row
    /// start 16-byte aligned, so kernels read them with 16-byte loads instead of 4-byte loads of 36-byte blocks. Requires
    /// K % 128 == 0 (a row size divisible by 16). Kernels see <see cref="ShaderTypes.F8E4M3_B32R"/>.
    /// </summary>
    Fp8B32Split,
    /// <summary>
    /// The <see cref="Fp8B32Split"/> layout for 128-value blocks (132-byte blocks). Requires K % 512 == 0. Kernels see
    /// <see cref="ShaderTypes.F8E4M3_B128R"/>.
    /// </summary>
    Fp8B128Split,
    /// <summary>
    /// The <see cref="Fp8B128Split"/> rows in groups of 128 rows: [128 rows of K codes][K/128 blocks of the 128 rows' f32 scales],
    /// so that a K block's scales of consecutive rows are adjacent (the hand-written FP8 GEMM copies a tile's scales with a few
    /// 16-byte copies instead of one 4-byte load per row). The repacked unit is the 128-row group; requires K % 512 == 0 and a row
    /// count divisible by 128. Kernels see <see cref="ShaderTypes.F8E4M3_B128G"/>.
    /// </summary>
    Fp8B128Grouped,
    /// <summary>
    /// The <see cref="Fp8B128Grouped"/> layout with power-of-two scales: each row's 128-value block is requantized to the scale
    /// 2^ceil(log2(amax / 448)) (codes rounded to nearest even), so that the scales are exact UE8M0 values for the block-scaled MMA
    /// (<see cref="Runtime.DeviceFeatures.BlockScaledFp8"/>). Rows whose blocks share one scale (per-channel / per-tensor checkpoints) keep
    /// their codes and exact scale instead; the block-scaled GEMM applies the scale's mantissa in its epilogue
    /// (<see cref="Fp8PowerOfTwoScales.Requantize"/>, #1339). Kernels see <see cref="ShaderTypes.F8E4M3_B128G"/>.
    /// </summary>
    Fp8B128GroupedUe8m0,
    /// <summary>
    /// NVFP4 rows ({ u8 d[4]; u8 qs[32] } per 64 values) in planar groups of 128 rows, the layout of the FP4 activation rows
    /// (<c>quantize_fp4.cu</c>): [128 rows of K/2 code bytes][K/128 blocks of 1 KB: the 128 rows' 8 UE4M3 scales]. The FP4 GEMM
    /// (<c>gemm_fp4_native.cu</c>, <c>F4_WP</c>) then copies a weight tile's 128 values of K as 64 code bytes plus 8 scale bytes per row
    /// (tensor copies of 64-byte rows, one bulk copy of the scales) and reads its B fragments by <c>ldmatrix</c>, as it reads the
    /// activations. The repacked unit is the 128-row group; requires K % 256 == 0 and a row count divisible by 128. Kernels see
    /// <see cref="ShaderTypes.NVFP4P"/>.
    /// </summary>
    Nvfp4Planar,
    /// <summary>
    /// <see cref="Nvfp4Planar"/> for NVFP4_GS rows ({ f32 g; u8 d[4]; u8 qs[32] }, g the same in every block of a row): after the
    /// scale blocks the 128 rows' f32 g. A group takes 128 · (K/2 + K/16 + 4) bytes (<see cref="WeightRepacker.PlanarFp4GsGroupBytes"/>)
    /// instead of the source's 128 · K/64 · 40: the source repeats g in every block (#1269, ~9 % of the weight). Kernels see
    /// <see cref="ShaderTypes.NVFP4P_GS"/>, whose type size is the source's and must not be used for addressing
    /// (<see cref="WeightRepacker.DeviceRowsBytes"/>).
    /// </summary>
    Nvfp4GsPlanar,
    /// <summary>
    /// bf16 values → f16 values (same size), for the 16-bit library GEMM (<see cref="Runtime.DeviceFeatures.LibraryGemm"/>), which takes
    /// both operands in one type: the f16 activation copies of the generated GEMMs and the weights rounded to f16 as those GEMMs round
    /// them on load. Kernels see <see cref="Sharplight.Tensors.DataType.F16"/>.
    /// </summary>
    Bf16ToF16,
    /// <summary>
    /// Q4Z_G32 rows (20-byte blocks { f16 d; f16 z; u8 qs[16] }) whose zero points are integer codes 0..15
    /// (<see cref="Models.WeightInfo.IntegerZero"/>: AWQ / GPTQ / compressed-tensors) → 148-byte blocks of 8 groups { u8 qs[4][16]; f16 d[8];
    /// u8 z[4]; u8 qs[4][16] }: group i's code bytes unchanged at 16 i (+ 20 from group 4), its f16 scale d[i], its zero point in nibble
    /// i % 2 of z[i / 2]. 148 instead of 160 bytes per 256 values (0.578 bytes per value, the f16 scale plus 4-bit zero of vLLM's Marlin, #2344),
    /// so the bandwidth-bound decode GEMMs read 7.5 % fewer bytes. Each 128-value half of a block (codes, scales, zeros) is one contiguous
    /// 84-byte range, the int8 GEMM's K step. Requires K % 256 == 0. Kernels see <see cref="ShaderTypes.Q4Z_G32C"/>; the decode is Q4Z_G32's
    /// bit for bit.
    /// </summary>
    Q4zG32Compact,
}
