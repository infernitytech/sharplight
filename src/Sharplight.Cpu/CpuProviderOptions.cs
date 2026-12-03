namespace Sharplight.Cpu;

/// <summary>Settings of <see cref="CpuProvider"/> (bindable from configuration, e.g. with <c>services.AddCpuProvider(o => ...)</c>).</summary>
public sealed class CpuProviderOptions
{
    /// <summary>
    /// The provider's default degree of parallelism of the CPU kernels, set when it opens its device, or <see langword="null"/> (default)
    /// to keep the current one (<c>SHARPLIGHT_CPU_THREADS</c>, otherwise the logical processor count). <see cref="Runtime.DeviceOptions.Threads"/>
    /// of a device open takes precedence: this is the per-provider default (e.g. from configuration), that the per-open choice (e.g. a
    /// host's <c>cpuThreads</c>). The degree of parallelism is process-wide.
    /// </summary>
    public int? Threads { get; set; }
}
