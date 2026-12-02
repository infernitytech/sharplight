using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Package.Tests;

/// <summary>
/// A device that runs on a CPU device but declares a code tier and a binary tier like a GPU and records one
/// <c>kernel/&lt;graph&gt;/&lt;segment&gt;</c> entry per compiled segment into the model-level cache, so tests can see which graphs a
/// precompilation compiled. Devices with the same driver share their binary tier (an identical GPU).
/// </summary>
/// <param name="inner">The CPU device that really compiles.</param>
/// <param name="driver">Driver version; part of the binary tier's descriptor.</param>
/// <param name="index">Device index (display name "Recording GPU index").</param>
/// <param name="sizeDependent">Also records a <c>kernel/&lt;graph&gt;/&lt;segment&gt;/C&lt;context&gt;</c> entry per segment, whose key depends on
/// the compilation's context length: a kernel whose macros depend on the load's sizes (Vulkan's cache writes and rope rows
/// at another <c>--ctx</c> / <c>--slots</c>, #857).</param>
public sealed class RecordingArtifactDevice(IComputeDevice inner, string driver = "1", int index = 0, bool sizeDependent = false) : IComputeDevice
{
    public DeviceInfo Info { get; } = new()
    {
        Provider = "fake",
        Index = index,
        Name = $"Recording GPU {index}",
        Kind = DeviceKind.DiscreteGpu,
        Driver = driver,
        Features = new HashSet<string>(),
    };

    public long AvailableMemory => inner.AvailableMemory;

    public IReadOnlyList<ArtifactTarget> ArtifactTargets { get; } =
    [
        new ArtifactTarget(FakeArtifactDevice.Code(), [ArtifactDescriptorKeys.Target], ["kernel/"]),
        new ArtifactTarget(FakeArtifactDevice.Binary(driver), [ArtifactDescriptorKeys.Vendor, ArtifactDescriptorKeys.Device, ArtifactDescriptorKeys.Driver], ["fake/"]),
    ];

    public OpSupport Supports(Node node) => inner.Supports(node);

    public ICompiledSegment Compile(GraphSegment segment, CompileOptions options)
    {
        // As the kernel compiler does: entries the cache already has (stored with the model) are served, not put again.
        var key = $"kernel/{segment.Graph.Name}/{segment.Index}";
        if (options.CacheFor?.Invoke(this) is { } cache)
        {
            string[] keys = sizeDependent ? [key, $"{key}/C{options.ContextLength}"] : [key];
            foreach (var k in keys.Where(k => !cache.TryGet(k, out _)))
            {
                cache.Put(k, new byte[] { 1 });
            }
        }

        return inner.Compile(segment, options);
    }

    public DeviceProfile CreateProfile() => new()
    {
        Provider = Info.Provider,
        Name = Info.Name,
        CodeTarget = "spirv_1_6",
        SubgroupSize = 32,
        MaxSharedMemory = 49152,
    };

    public void Dispose()
    {
        // The inner device is shared by the tests.
    }
}
