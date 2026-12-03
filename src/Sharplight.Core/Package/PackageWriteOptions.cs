namespace Sharplight.Package;

/// <summary>
/// What every <see cref="PackageTools"/> operation that writes a new package (convert, optimize, quantize, rebuild) has in common.
/// </summary>
public abstract class PackageWriteOptions
{
    /// <summary>Creates the options.</summary>
    private protected PackageWriteOptions()
    {
    }

    /// <summary>
    /// Store the precompiled artifact sets of the source package with the result (default true, false for quantization). Code entries are
    /// content addressed (a kernel the new graphs no longer use is never asked for) and the driver validates pipeline caches, so they stay
    /// valid; precompile the result for kernels that changed.
    /// </summary>
    public bool KeepArtifacts { get; set; } = true;
}
