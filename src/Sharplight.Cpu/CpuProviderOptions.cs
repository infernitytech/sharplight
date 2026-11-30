namespace Sharplight.Cpu;

/// <summary>Settings of <see cref="CpuProvider"/> (bindable from configuration, e.g. with <c>services.AddCpuProvider(o => ...)</c>).</summary>
public sealed class CpuProviderOptions
{
    /// <summary>
    /// The degree of parallelism of the CPU kernels set when the provider opens its device, or <see langword="null"/> (default) to keep
    /// the current one (<c>SHARPLIGHT_CPU_THREADS</c>, otherwise the logical processor count). A device opened with a <c>threads</c>
    /// entry in <see cref="Runtime.DeviceOptions.Settings"/> uses that instead. The degree of parallelism is process-wide.
    /// </summary>
    public int? Threads { get; set; }
}
