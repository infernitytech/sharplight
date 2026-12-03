namespace Sharplight.Cuda;

/// <summary>Options of the CUDA execution provider (<c>services.AddCudaProvider(options => ...)</c>).</summary>
public sealed class CudaProviderOptions
{
    /// <summary>
    /// Lists integrated GPUs (Jetson / GB10-class devices with memory shared with the host) as well as discrete ones. Default:
    /// <see langword="true"/>.
    /// </summary>
    public bool IncludeIntegrated { get; set; } = true;

    /// <summary>
    /// A directory with NVRTC, its builtins library and the floating-point headers, searched before those of the
    /// <c>Sharplight.Cuda.Runtime</c> package (next to the application or in its <c>runtimes/&lt;rid&gt;/native</c> folder), or
    /// <see langword="null"/> (default) for the package's only. The native libraries are loaded once per process, on first use: set it
    /// before, a different directory afterwards throws <see cref="InvalidOperationException"/>. Without it the variable
    /// <c>SHARPLIGHT_CUDA_RUNTIME_DIR</c> applies.
    /// </summary>
    public string? RuntimeDirectory { get; set; }

    /// <summary>
    /// A directory with cuBLASLt (<c>libcublasLt.so.13</c> / <c>cublasLt64_13.dll</c>), searched before the runtime directories (where
    /// the optional <c>Sharplight.Cuda.Blas</c> package puts it), or <see langword="null"/> (default). Loaded once per process like
    /// <see cref="RuntimeDirectory"/>. Without it the variable <c>SHARPLIGHT_CUDA_BLAS_DIR</c> applies.
    /// </summary>
    public string? BlasDirectory { get; set; }
}
