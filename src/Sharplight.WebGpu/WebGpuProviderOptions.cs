namespace Sharplight.WebGpu;

/// <summary>Options of the <see cref="WebGpuProvider"/>.</summary>
public sealed class WebGpuProviderOptions
{
    /// <summary>
    /// The webgpu.h library (wgpu-native or Dawn: a file, or a directory holding <c>libwgpu_native</c> / <c>libwebgpu_dawn</c>), or
    /// <see langword="null"/> for <c>SHARPLIGHT_WEBGPU_LIBRARY</c>, then the application's folder and the loader's search. Read once per
    /// process: a different value after the library was loaded throws.
    /// </summary>
    public string? LibraryPath { get; set; }

    /// <summary>
    /// True to use the implementation's fallback (software) adapter, e.g. Mesa's lavapipe under wgpu-native, instead of the
    /// high-performance one: tests and machines whose GPUs are reserved for other work.
    /// </summary>
    public bool ForceFallbackAdapter { get; set; }

    /// <summary>
    /// Device memory the placement may plan with, in bytes; 0 (default) for 8 GiB. WebGPU does not report the memory of a device.
    /// </summary>
    public long MemoryBytes { get; set; }

    /// <summary>
    /// True to compile every kernel with Chromium's <c>enable chromium_disable_uniformity_analysis;</c> extension (#2130). Tint (Dawn,
    /// Chrome) rejects a <c>workgroupBarrier</c> after control flow that depends on a value loaded through an emulated pointer (a read-write
    /// storage buffer), which kernels such as the decode attention use; the extension turns that analysis off. Chrome accepts it only with
    /// unsafe WebGPU APIs (<c>--enable-unsafe-webgpu</c> / Dawn's <c>allow_unsafe_apis</c>), so it is for development and tests until the
    /// kernels prove their uniformity (docs/notes/webgpu.md "Browser").
    /// </summary>
    public bool DisableUniformityAnalysis { get; set; }
}
