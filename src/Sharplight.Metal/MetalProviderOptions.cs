namespace Sharplight.Metal;

/// <summary>Options of the Metal execution provider (<c>services.AddMetalProvider(options => ...)</c>).</summary>
public sealed class MetalProviderOptions
{
    /// <summary>
    /// Lists GPUs without unified memory (the discrete GPUs of Intel Macs) as well as Apple silicon. Default: <see langword="false"/>; the
    /// kernels and buffer placement are tuned for shared storage, and on Intel Macs with discrete GPUs the Vulkan provider (with the
    /// Sharplight.Vulkan.MoltenVK package) remains the better choice.
    /// </summary>
    public bool IncludeDiscrete { get; set; }
}
