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
}
