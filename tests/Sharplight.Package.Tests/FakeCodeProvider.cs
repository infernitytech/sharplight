using Sharplight.Runtime;

namespace Sharplight.Package.Tests;

/// <summary>
/// An execution provider with one <see cref="RecordingArtifactDevice"/> per given driver version (equal drivers: identical GPUs) that
/// implements both precompilation stages: the portable stage runs the workload on a recording device of the profile, the device stage
/// returns one <c>fake/binary/...</c> entry per kernel. Counts the calls of each stage.
/// </summary>
/// <param name="cpu">The CPU device the recording devices compile on.</param>
/// <param name="drivers">Driver version of each device.</param>
public sealed class FakeCodeProvider(IComputeDevice cpu, IReadOnlyList<string> drivers) : IExecutionProvider
{
    public string Name => "fake";

    public string? PortableCodeFormat => "spirv_1_6";

    public int PortableCalls { get; private set; }

    public int DeviceCalls { get; private set; }

    /// <summary>
    /// When set, the device stage returns one <c>fake/binary_archive</c> entry with these bytes instead of one entry per kernel: a
    /// single-blob set whose key stays the same when its content changes (Metal's binary archive, Vulkan's pipeline cache; #736).
    /// </summary>
    public byte[]? Archive { get; set; }

    /// <summary>Records size-dependent kernels too (<see cref="RecordingArtifactDevice"/>'s <c>sizeDependent</c>).</summary>
    public bool SizeDependentKernels { get; init; }

    /// <summary>Fails the device stage of devices with this driver (a driver error), or null.</summary>
    public string? FailingDriver { get; init; }

    public ProviderAvailability CheckAvailability() => ProviderAvailability.Available();

    public IReadOnlyList<DeviceInfo> GetDevices() => [.. drivers.Select((driver, index) => new RecordingArtifactDevice(cpu, driver, index).Info)];

    /// <summary>The options of every device opened and every portable compilation, in order.</summary>
    public List<DeviceOptions?> Options { get; } = [];

    public IComputeDevice OpenDevice(DeviceInfo device, DeviceOptions? options = null)
    {
        Options.Add(options);
        return new RecordingArtifactDevice(cpu, device.Driver, device.Index, SizeDependentKernels);
    }

    public bool CanCompileFor(DeviceProfile profile) => profile.Provider == Name;

    public Task<PortableCodeSet> CompilePortableAsync(PortableCompilationRequest request, CancellationToken cancellationToken = default)
    {
        PortableCalls++;
        Options.Add(request.DeviceOptions);
        var device = new RecordingArtifactDevice(cpu, sizeDependent: SizeDependentKernels);
        var artifacts = new CompilationArtifacts(request.Stored);
        request.Workload(device, artifacts, cancellationToken);
        return Task.FromResult(artifacts.PortableCodeFor(device));
    }

    public Task<DeviceCodeSet> CompileDeviceSpecificAsync(IComputeDevice device, PortableCodeSet portable, CancellationToken cancellationToken = default)
    {
        DeviceCalls++;
        if (device.Info.Driver == FailingDriver)
        {
            throw new InvalidOperationException("driver error");
        }

        var target = device.ArtifactTargets.Single(t => t.Tier == ArtifactTiers.Binary);
        var entries = Archive is { } archive
            ? new Dictionary<string, ReadOnlyMemory<byte>> { ["fake/binary_archive"] = archive }
            : portable.Entries.ToDictionary(e => "fake/binary/" + e.Key, e => (ReadOnlyMemory<byte>)new byte[] { 2, 2 });
        return Task.FromResult(new DeviceCodeSet(Name, device.Info.Name, target.Descriptor, entries));
    }

    public void Dispose()
    {
    }
}
