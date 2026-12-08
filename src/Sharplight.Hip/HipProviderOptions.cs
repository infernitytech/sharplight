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

    /// <summary>
    /// The most hiprtc worker processes kernels compile in (#2399: hiprtc compiles one kernel at a time per process), 0 to compile
    /// in this process, or <see langword="null"/> (default) for <c>SHARPLIGHT_HIP_COMPILE_PROCESSES</c>, else half the logical
    /// processors. Workers start on demand, run the <c>sharplight-hiprtc</c> program shipped next to Sharplight.Hip (Linux), load the
    /// same hiprtc as this process and end after a few idle seconds; without the program the kernels compile in this process. The
    /// setting is process-wide (the last provider constructed with a value wins); kernel compilation threads
    /// (<c>SHARPLIGHT_COMPILE_THREADS</c>) bound the workers busy at once.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The provider is constructed with a negative value.</exception>
    public int? CompileProcesses { get; set; }
}
