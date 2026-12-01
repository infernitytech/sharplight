namespace Sharplight.Hosting.Fit;

/// <summary>Which memory figure "does it fit this machine" decisions count (<see cref="DeviceMemory.UsableBytes"/>).</summary>
public enum FitMemoryMode
{
    /// <summary>
    /// The memory a device could give a model once this app's models are unloaded: the driver's capacity where an opened device reports
    /// one, else the installed memory (the CPU's whole RAM, a GPU's whole VRAM), whatever other applications hold. The default.
    /// </summary>
    Installed,

    /// <summary>
    /// Only the memory that is actually free now (RAM: MemAvailable within the process's cgroup limit; VRAM: the driver's free memory or
    /// budget), what other applications and resident models hold taken off. Unloading resident models still shows as
    /// <see cref="FitVerdict.FitsAfterUnloading"/>.
    /// </summary>
    Available,
}
