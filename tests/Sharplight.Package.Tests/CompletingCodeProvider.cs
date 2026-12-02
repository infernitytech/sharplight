using Sharplight.Runtime;

namespace Sharplight.Package.Tests;

/// <summary>
/// A provider for <see cref="FakeArtifactDevice"/> whose portable stage adds a <c>lib/&lt;hash&gt;</c> entry per recorded
/// <c>kernel/&lt;hash&gt;</c> (as Metal adds metallibs to the MSL), when <see cref="Completes"/> is set; otherwise it keeps the interface's
/// default (no completion). Its device stage records the portable code it was given.
/// </summary>
public sealed class CompletingCodeProvider : IExecutionProvider
{
    public const string LibraryPrefix = "lib/";

    public string Name => "fake";

    public string? PortableCodeFormat => "spirv_1_6";

    /// <summary>Whether <see cref="IExecutionProvider.CompletePortableCodeAsync"/> adds library entries.</summary>
    public bool Completes { get; init; } = true;

    /// <summary>The portable code of every completion call, in order.</summary>
    public List<PortableCodeSet> Completed { get; } = [];

    /// <summary>The portable code of every device-stage call, in order.</summary>
    public List<PortableCodeSet> DeviceStageInputs { get; } = [];

    public ProviderAvailability CheckAvailability() => ProviderAvailability.Available();

    public IReadOnlyList<DeviceInfo> GetDevices() => [new FakeArtifactDevice().Info];

    public IComputeDevice OpenDevice(DeviceInfo device, DeviceOptions? options = null) => new FakeArtifactDevice();

    public bool CanCompileFor(DeviceProfile profile) => profile.Provider == Name;

    public Task<PortableCodeSet> CompilePortableAsync(PortableCompilationRequest request, CancellationToken cancellationToken = default)
        => throw new NotSupportedException();

    public Task<PortableCodeSet> CompletePortableCodeAsync(IComputeDevice device, PortableCodeSet portable, ICompilationCacheStore? stored = null,
        CancellationToken cancellationToken = default)
    {
        Completed.Add(portable);
        if (!Completes)
        {
            return Task.FromResult(portable);
        }

        var entries = new Dictionary<string, ReadOnlyMemory<byte>>(portable.Entries, StringComparer.Ordinal);
        foreach (var (key, data) in portable.Entries.Where(e => e.Key.StartsWith("kernel/", StringComparison.Ordinal)).ToList())
        {
            entries[LibraryPrefix + key["kernel/".Length..]] = new byte[] { 9, data.Span[0] };
        }

        return Task.FromResult(new PortableCodeSet(portable.Provider, portable.Descriptor, entries, portable.ReusedEntries));
    }

    public Task<DeviceCodeSet> CompileDeviceSpecificAsync(IComputeDevice device, PortableCodeSet portable, CancellationToken cancellationToken = default)
    {
        DeviceStageInputs.Add(portable);
        var target = device.ArtifactTargets.Single(t => t.Tier == ArtifactTiers.Binary);
        return Task.FromResult(new DeviceCodeSet(Name, device.Info.Name, target.Descriptor,
            new Dictionary<string, ReadOnlyMemory<byte>> { [FakeArtifactDevice.BinaryKey] = new byte[] { 2 } }));
    }

    public void Dispose()
    {
    }
}
