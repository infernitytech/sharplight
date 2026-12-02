using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Package.Tests;

/// <summary>
/// A device that only describes artifact targets the way the Vulkan device does: a code tier (<c>kernel/*</c>, matched on the code
/// target) and a binary tier (everything else, matched on vendor, device and driver). Cannot compile.
/// </summary>
public sealed class FakeArtifactDevice(string codeTarget = "spirv_1_6", string driver = "1", int subgroup = 32, string? compiler = null, ArtifactStore? store = null,
    string device = "uuid-1") : IComputeDevice
{
    public const string BinaryKey = "fake/pipeline_cache";

    public DeviceInfo Info { get; } = new() { Provider = "fake", Index = 0, Name = "Fake GPU", Kind = DeviceKind.DiscreteGpu, Driver = driver };

    public long AvailableMemory => 0;

    public IReadOnlyList<ArtifactTarget> ArtifactTargets { get; } =
    [
        new ArtifactTarget(Code(codeTarget, subgroup, compiler: compiler), [ArtifactDescriptorKeys.Target], ["kernel/"]),
        new ArtifactTarget(Binary(driver, device: device), [ArtifactDescriptorKeys.Vendor, ArtifactDescriptorKeys.Device, ArtifactDescriptorKeys.Driver], []),
    ];

    public ArtifactStore? ArtifactStore => store;

    public static Dictionary<string, string> Code(string target = "spirv_1_6", int subgroup = 32, string provider = "fake", string? compiler = null)
    {
        var descriptor = CodeWithoutCompiler(target, subgroup, provider);
        if (compiler is not null)
        {
            descriptor[ArtifactDescriptorKeys.Compiler] = compiler;
        }

        return descriptor;
    }

    private static Dictionary<string, string> CodeWithoutCompiler(string target, int subgroup, string provider) => new()
    {
        [ArtifactDescriptorKeys.Provider] = provider,
        [ArtifactDescriptorKeys.Tier] = ArtifactTiers.Code,
        [ArtifactDescriptorKeys.Kind] = "spirv",
        [ArtifactDescriptorKeys.Target] = target,
        [ArtifactDescriptorKeys.Subgroup] = subgroup.ToString(System.Globalization.CultureInfo.InvariantCulture),
    };

    public static Dictionary<string, string> Binary(string driver = "1", string provider = "fake", string device = "uuid-1") => new()
    {
        [ArtifactDescriptorKeys.Provider] = provider,
        [ArtifactDescriptorKeys.Tier] = ArtifactTiers.Binary,
        [ArtifactDescriptorKeys.Kind] = "pipeline-cache",
        [ArtifactDescriptorKeys.Vendor] = "10de",
        [ArtifactDescriptorKeys.Device] = device,
        [ArtifactDescriptorKeys.Driver] = driver,
    };

    public OpSupport Supports(Node node) => throw new NotSupportedException();

    public ICompiledSegment Compile(GraphSegment segment, CompileOptions options) => throw new NotSupportedException();

    public void Dispose()
    {
    }
}
