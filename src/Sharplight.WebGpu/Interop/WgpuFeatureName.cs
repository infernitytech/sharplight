namespace Sharplight.WebGpu.Interop;

/// <summary>Optional device feature. Values from <c>webgpu.h</c>.</summary>
internal enum WgpuFeatureName
{
    CoreFeaturesAndLimits = 0x00000001,
    DepthClipControl = 0x00000002,
    Depth32FloatStencil8 = 0x00000003,
    TextureCompressionBC = 0x00000004,
    TextureCompressionBCSliced3D = 0x00000005,
    TextureCompressionETC2 = 0x00000006,
    TextureCompressionASTC = 0x00000007,
    TextureCompressionASTCSliced3D = 0x00000008,
    TimestampQuery = 0x00000009,
    IndirectFirstInstance = 0x0000000a,
    ShaderF16 = 0x0000000b,
    RG11B10UfloatRenderable = 0x0000000c,
    BGRA8UnormStorage = 0x0000000d,
    Float32Filterable = 0x0000000e,
    Float32Blendable = 0x0000000f,
    ClipDistances = 0x00000010,
    DualSourceBlending = 0x00000011,
    Subgroups = 0x00000012,
    TextureFormatsTier1 = 0x00000013,
    TextureFormatsTier2 = 0x00000014,
    PrimitiveIndex = 0x00000015,
    TextureComponentSwizzle = 0x00000016,

    /// <summary>
    /// wgpu-native's immediate data (<c>WGPUNativeFeature_Immediates</c> of <c>wgpu.h</c>): <c>var&lt;immediate&gt;</c> in WGSL, set per dispatch
    /// with <c>wgpuComputePassEncoderSetImmediates</c> (push constants on Vulkan).
    /// </summary>
    NativeImmediates = 0x00030001,

    /// <summary>wgpu-native's subgroup operations in compute shaders (<c>WGPUNativeFeature_Subgroup</c> of <c>wgpu.h</c>); wgpu-native v29 does not report <see cref="Subgroups"/>.</summary>
    NativeSubgroup = 0x00030021,
}
