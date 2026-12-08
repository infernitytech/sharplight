using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

/// <summary>Internal data types for repacked weights.</summary>
internal static class ShaderTypes
{
    /// <summary>Q8_0 in <see cref="WeightRepack.Q8_0Split"/> layout (same 34 bytes per 32 values).</summary>
    public static readonly DataType Q8_0R = DataType.Register("q8_0r", DataTypeKind.Quantized, 32, 34);

    /// <summary>MXFP4 in <see cref="WeightRepack.Mxfp4Split"/> layout (same 17 bytes per 32 values).</summary>
    public static readonly DataType MXFP4R = DataType.Register("mxfp4r", DataTypeKind.Quantized, 32, 17);

    /// <summary>F8E4M3_B32 in <see cref="WeightRepack.Fp8B32Split"/> layout (same 36 bytes per 32 values).</summary>
    public static readonly DataType F8E4M3_B32R = DataType.Register("f8e4m3_b32r", DataTypeKind.Quantized, 32, 36);

    /// <summary>F8E4M3_B128 in <see cref="WeightRepack.Fp8B128Split"/> layout (same 132 bytes per 128 values).</summary>
    public static readonly DataType F8E4M3_B128R = DataType.Register("f8e4m3_b128r", DataTypeKind.Quantized, 128, 132);

    /// <summary>F8E4M3_B128 in <see cref="WeightRepack.Fp8B128Grouped"/> layout (same 132 bytes per 128 values, in groups of 128 rows).</summary>
    public static readonly DataType F8E4M3_B128G = DataType.Register("f8e4m3_b128g", DataTypeKind.Quantized, 128, 132);

    /// <summary>NVFP4 in <see cref="WeightRepack.Nvfp4Planar"/> layout (same 36 bytes per 64 values, in groups of 128 rows).</summary>
    public static readonly DataType NVFP4P = DataType.Register("nvfp4p", DataTypeKind.Quantized, 64, 36);

    /// <summary>
    /// NVFP4_GS in <see cref="WeightRepack.Nvfp4GsPlanar"/> layout, in groups of 128 rows. Registered with the source's 40 bytes per 64 values
    /// (kernels derive K / 64 from that row size), but its groups take <see cref="WeightRepacker.PlanarFp4GsGroupBytes"/>: matrix, expert and
    /// row-group strides come from <see cref="WeightRepacker.DeviceRowsBytes"/>, never from <see cref="DataType.ByteSize"/> (#1269).
    /// </summary>
    public static readonly DataType NVFP4P_GS = DataType.Register("nvfp4p_gs", DataTypeKind.Quantized, 64, 40);

    /// <summary>
    /// Q4Z_G32 in <see cref="WeightRepack.Q4zG32Compact"/> layout: 148-byte blocks of 256 values (8 groups of 32) with 4-bit zero points,
    /// 0.578 bytes per value instead of Q4Z_G32's 0.625 (#2344).
    /// </summary>
    public static readonly DataType Q4Z_G32C = DataType.Register("q4z_g32c", DataTypeKind.Quantized, 256, 148);
}
