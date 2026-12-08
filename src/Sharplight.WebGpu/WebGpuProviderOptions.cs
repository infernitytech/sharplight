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
    /// storage buffer); the kernels hand such values through <c>workgroupUniformLoad</c> (<c>SL_UNIFORM</c>, #2146), so this is a
    /// diagnostic for a kernel that still fails (find them with <c>tools/webgpu-browser/check-wgsl.sh</c>). Chrome accepts the extension
    /// only with unsafe WebGPU APIs (<c>--enable-unsafe-webgpu</c> / Dawn's <c>allow_unsafe_apis</c>), never in end users' browsers
    /// (docs/notes/webgpu.md "Browser").
    /// </summary>
    public bool DisableUniformityAnalysis { get; set; }

    /// <summary>
    /// The subgroup width the kernels are compiled for, or <see langword="null"/> (default) to follow the adapter: its subgroup size when
    /// every shader runs with the same one, else logical subgroups of its smallest size (built from the hardware's larger ones), and
    /// subgroups of one lane on an adapter without subgroup operations (#2131). A power of two up to the adapter's smallest subgroup
    /// size picks logical subgroups of that many lanes; 1 compiles without subgroup operations. <c>SHARPLIGHT_WEBGPU_SUBGROUP_SIZE</c>
    /// sets it where the options are not at hand (measurements, the shared kernel test suite).
    /// </summary>
    public int? SubgroupSize { get; set; }
}
