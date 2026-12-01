using Sharplight.Runtime;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// An available provider that only lists devices; with <paramref name="open"/> they can be opened (<see cref="Opened"/> records which),
/// with <paramref name="memory"/> their live memory is known without opening them.
/// </summary>
internal sealed class ListedProvider(string name, IReadOnlyList<DeviceInfo> devices, Func<DeviceInfo, IComputeDevice>? open = null,
    Func<DeviceInfo, DeviceMemoryInfo?>? memory = null) : IExecutionProvider
{
    public string Name => name;

    public List<int> Opened { get; } = [];

    /// <summary>The options of the last open.</summary>
    public DeviceOptions? OpenOptions { get; private set; }

    public string? PortableCodeFormat => null;

    public ProviderAvailability CheckAvailability() => ProviderAvailability.Available();

    public IReadOnlyList<DeviceInfo> GetDevices() => devices;

    public IComputeDevice OpenDevice(DeviceInfo device, DeviceOptions? options = null)
    {
        Opened.Add(device.Index);
        OpenOptions = options;
        return open is null ? throw new NotSupportedException() : open(device);
    }

    public DeviceMemoryInfo? QueryMemory(DeviceInfo device) => memory?.Invoke(device);

    public bool CanCompileFor(DeviceProfile profile) => false;

    public Task<PortableCodeSet> CompilePortableAsync(PortableCompilationRequest request, CancellationToken cancellationToken = default) =>
        throw new NotSupportedException();

    public Task<DeviceCodeSet> CompileDeviceSpecificAsync(IComputeDevice device, PortableCodeSet portable, CancellationToken cancellationToken = default) =>
        throw new NotSupportedException();

    public void Dispose()
    {
    }
}
