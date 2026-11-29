using Sharplight.Runtime;

namespace Sharplight.Package.Tests;

/// <summary>
/// <see cref="FakeCodeProvider"/> that also compiles device code for a profile without the device (<see cref="IOfflineDeviceCodeCompiler"/>,
/// as CUDA's per-architecture cubins): one <c>fake/arch/...</c> entry per kernel, kind <c>fake-arch</c>. Counts the offline calls.
/// </summary>
/// <param name="inner">The provider the rest delegates to.</param>
public sealed class FakeOfflineCodeProvider(FakeCodeProvider inner) : IExecutionProvider, IOfflineDeviceCodeCompiler
{
    public string Name => inner.Name;

    public string? PortableCodeFormat => inner.PortableCodeFormat;

    public int OfflineCalls { get; private set; }

    public ProviderAvailability CheckAvailability() => inner.CheckAvailability();

    public IReadOnlyList<DeviceInfo> GetDevices() => inner.GetDevices();

    public IComputeDevice OpenDevice(DeviceInfo device, DeviceOptions? options = null) => inner.OpenDevice(device, options);

    public bool CanCompileFor(DeviceProfile profile) => inner.CanCompileFor(profile);

    public Task<PortableCodeSet> CompilePortableAsync(PortableCompilationRequest request, CancellationToken cancellationToken = default)
        => inner.CompilePortableAsync(request, cancellationToken);

    public Task<DeviceCodeSet> CompileDeviceSpecificAsync(IComputeDevice device, PortableCodeSet portable, CancellationToken cancellationToken = default)
        => inner.CompileDeviceSpecificAsync(device, portable, cancellationToken);

    public bool CanCompileDeviceCodeFor(DeviceProfile profile) => CanCompileFor(profile);

    public async Task<OfflineCodeSets> CompileWithDeviceCodeAsync(PortableCompilationRequest request, CancellationToken cancellationToken = default)
    {
        OfflineCalls++;
        var portable = await inner.CompilePortableAsync(request, cancellationToken);
        var descriptor = new Dictionary<string, string>
        {
            [ArtifactDescriptorKeys.Provider] = Name,
            [ArtifactDescriptorKeys.Tier] = ArtifactTiers.Binary,
            [ArtifactDescriptorKeys.Kind] = "fake-arch",
            [ArtifactDescriptorKeys.Target] = "arch_1",
        };
        var entries = portable.Entries.ToDictionary(e => "fake/arch/" + e.Key, e => (ReadOnlyMemory<byte>)new byte[] { 3, 3 });
        return new OfflineCodeSets(portable, new DeviceCodeSet(Name, request.Target!.Name, descriptor, entries));
    }

    public void Dispose()
    {
    }
}
