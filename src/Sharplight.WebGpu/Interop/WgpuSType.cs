namespace Sharplight.WebGpu.Interop;

/// <summary>Structure type tag of a chained struct. Values from <c>webgpu.h</c>.</summary>
internal enum WgpuSType
{
    ShaderSourceSPIRV = 0x00000001,
    ShaderSourceWGSL = 0x00000002,
    RenderPassMaxDrawCount = 0x00000003,
    SurfaceSourceMetalLayer = 0x00000004,
    SurfaceSourceWindowsHWND = 0x00000005,
    SurfaceSourceXlibWindow = 0x00000006,
    SurfaceSourceWaylandSurface = 0x00000007,
    SurfaceSourceAndroidNativeWindow = 0x00000008,
    SurfaceSourceXCBWindow = 0x00000009,
    SurfaceColorManagement = 0x0000000a,
    RequestAdapterWebXROptions = 0x0000000b,
    TextureComponentSwizzleDescriptor = 0x0000000c,
    ExternalTextureBindingLayout = 0x0000000d,
    ExternalTextureBindingEntry = 0x0000000e,
    CompatibilityModeLimits = 0x0000000f,
    TextureBindingViewDimension = 0x00000010,

    /// <summary>wgpu-native's <c>WGPUSType_NativeLimits</c> (<c>wgpu.h</c>, <see cref="WgpuNativeLimits"/>).</summary>
    NativeLimits = 0x00030002,

    /// <summary>wgpu-native's <c>WGPUSType_PipelineLayoutExtras</c> (<c>wgpu.h</c>, <see cref="WgpuPipelineLayoutExtras"/>).</summary>
    PipelineLayoutExtras = 0x00030003,
}
