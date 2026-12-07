namespace Sharplight.Hip;

/// <summary>Options of the HIP execution provider (<c>services.AddHipProvider(options => ...)</c>).</summary>
public sealed class HipProviderOptions
{
    /// <summary>
    /// A directory with the HIP runtime (<c>libamdhip64.so.7</c> / <c>amdhip64_7.dll</c>) and hiprtc, searched before
    /// <c>$ROCM_PATH/lib</c> and <c>/opt/rocm/lib</c> (Windows: <c>%HIP_PATH%\bin</c>), or <see langword="null"/> (default). The native
    /// libraries are loaded once per process, on first use: set it before, a different directory afterwards throws
    /// <see cref="InvalidOperationException"/>. Without it the variable <c>SHARPLIGHT_HIP_RUNTIME_DIR</c> applies.
    /// </summary>
    public string? RuntimeDirectory { get; set; }
}
