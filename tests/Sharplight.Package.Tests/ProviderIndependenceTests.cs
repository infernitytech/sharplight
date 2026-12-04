using System.Text;
using Sharplight.Models;
using Sharplight.Runtime;
using Xunit;

namespace Sharplight.Package.Tests;

/// <summary>
/// The package format is provider-neutral (#689): artifact sets of any provider (Vulkan, Metal, CUDA or one this version has never heard
/// of) are opaque descriptors plus keyed entries, and a package stays readable, loadable and editable in a process where none of those
/// providers is present. This test project references only Sharplight.Core and the CPU provider, so every GPU provider is absent here.
/// </summary>
public class ProviderIndependenceTests
{
    private const uint FutureSectionKind = 99;

    private static ArtifactSet Set(IReadOnlyDictionary<string, string> descriptor, params (string Key, byte[] Data)[] entries)
    {
        var set = new ArtifactSet(descriptor);
        foreach (var (key, data) in entries)
        {
            set.Put(key, data);
        }

        return set;
    }

    private static Dictionary<string, string> Descriptor(string provider, string tier, string kind, params (string Key, string Value)[] more)
    {
        var d = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            [ArtifactDescriptorKeys.Provider] = provider,
            [ArtifactDescriptorKeys.Tier] = tier,
            [ArtifactDescriptorKeys.Kind] = kind,
        };
        foreach (var (key, value) in more)
        {
            d[key] = value;
        }

        return d;
    }

    /// <summary>Sets as the GPU providers write them, plus a provider, tier and kind no version of Sharplight knows.</summary>
    private static List<ArtifactSet> ForeignSets() =>
    [
        Set(Descriptor("vulkan", ArtifactTiers.Code, "spirv", (ArtifactDescriptorKeys.Target, "spirv_1_6")), ("kernel/v", [1, 2])),
        Set(Descriptor("metal", ArtifactTiers.Code, "msl", (ArtifactDescriptorKeys.Target, "metal")), ("kernel/m", [3]), ("metallib/m", [4, 4])),
        Set(Descriptor("cuda", ArtifactTiers.Binary, "cubin-arch", (ArtifactDescriptorKeys.Target, "sm_120")), ("cubin-arch/c", [5])),
        Set(Descriptor("npu", "weights-layout", "tiles", ("tile", "64x64")), ("layout/w", [6, 6, 6])),
    ];

    /// <summary>Appends a raw section (any kind, any bytes) and a new section table, as a newer writer would.</summary>
    private static void AppendRawSection(string path, PackageSectionKind kind, string name, byte[] body)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.ReadWrite);
        var (_, sections) = ModelPackage.ReadHeader(fs);
        fs.Seek(0, SeekOrigin.End);
        var section = PackageWriter.WriteSection(fs, kind, name, w => w.Write(body));
        PackageWriter.WriteTable(fs, [.. sections, section]);
    }

    /// <summary>An ARTS body in a format version this reader does not know (2).</summary>
    private static byte[] FutureFormatArtifactSet()
    {
        var ms = new MemoryStream();
        using (var w = new BinaryWriter(ms, Encoding.UTF8, leaveOpen: true))
        {
            w.Write(2);
            w.Write(new byte[64]);
        }

        return ms.ToArray();
    }

    /// <summary>An ARTS body whose entry directory points outside the section.</summary>
    private static byte[] DamagedArtifactSet()
    {
        var ms = new MemoryStream();
        using (var w = new BinaryWriter(ms, Encoding.UTF8, leaveOpen: true))
        {
            w.Write(1);
            w.Write(0);
            w.Write(1);
            MetadataCodec.WriteString(w, "kernel/x");
            w.Write(16L);
            w.Write(1L << 40);
        }

        return ms.ToArray();
    }

    private static string WritePackageWithForeignContent(TempDir tmp)
    {
        var p = tmp.File("foreign.slm");
        ModelPackage.Save(p, PackageTests.SmallDefinition(), ForeignSets());
        AppendRawSection(p, PackageSectionKind.ArtifactSet, "quantum.code.qasm.0123456789abcdef", FutureFormatArtifactSet());
        AppendRawSection(p, PackageSectionKind.ArtifactSet, "vulkan.binary.pipeline-cache.fedcba9876543210", DamagedArtifactSet());
        AppendRawSection(p, (PackageSectionKind)FutureSectionKind, "future", [7, 7, 7, 7]);
        return p;
    }

    private static void Dispose(ModelSource source)
    {
        foreach (var r in source.OwnedResources)
        {
            r.Dispose();
        }
    }

    [Fact]
    public void InspectionListsSetsOfAbsentProvidersAndReportsUnreadableOnes()
    {
        using var tmp = new TempDir();
        var p = WritePackageWithForeignContent(tmp);

        var info = ModelPackage.Inspect(p);
        Assert.Equal(["cuda", "metal", "npu", "vulkan"], info.ArtifactSets.Select(s => s.Provider).Order());
        var npu = info.ArtifactSets.Single(s => s.Provider == "npu");
        Assert.Equal(("weights-layout", "tiles", "64x64"), (npu.Tier, npu.Kind, npu.Descriptor["tile"]));
        Assert.Equal([("layout/w", 3L)], npu.Entries.Select(e => (e.Key, e.Size)));

        Assert.Equal(["quantum.code.qasm.0123456789abcdef", "vulkan.binary.pipeline-cache.fedcba9876543210"], info.UnreadableArtifactSets.Select(s => s.Id));
        var future = info.UnreadableArtifactSets[0];
        Assert.Equal("quantum", future.Provider);
        Assert.Equal(ArtifactTiers.Code, future.Descriptor[ArtifactDescriptorKeys.Tier]);
        Assert.Contains("format 2", future.Reason);
        Assert.Contains("outside", info.UnreadableArtifactSets[1].Reason);

        Assert.Contains(info.Sections, s => s.Kind == FutureSectionKind.ToString(System.Globalization.CultureInfo.InvariantCulture));
        Assert.DoesNotContain(FutureSectionKind.ToString(System.Globalization.CultureInfo.InvariantCulture), ModelPackage.SectionKinds);
        Assert.Equal("test_arch", info.Definition.Architecture);
    }

    [Fact]
    public void PackagesLoadWithoutTheProvidersTheirSetsAreFor()
    {
        using var tmp = new TempDir();
        var p = WritePackageWithForeignContent(tmp);

        var source = new ModelPackageImporter().Open(p);
        try
        {
            Assert.Equal(PackageTests.SmallDefinition().Weights["w"].ReadArray(), source.Weights["w"].ReadArray());
            Assert.True(source.Definition!.Graphs.ContainsKey("decode"));
            // Readable sets are offered to devices as they are; the undecodable ones are skipped.
            Assert.Equal(4, source.Artifacts!.ArtifactSets.Count);

            // No device here asks for any of them: the CPU declares no targets, and a GPU-like device of another provider matches none.
            var artifacts = new CompilationArtifacts(source.Artifacts);
            var cpu = new Cpu.CpuProvider();
            Assert.Null(artifacts.For(cpu.OpenDevice(cpu.GetDevices()[0])));
            var device = new FakeArtifactDevice();
            Assert.All(device.ArtifactTargets, t => Assert.Empty(CompilationArtifacts.Matching(source.Artifacts, t)));
            var cache = artifacts.For(device)!;
            Assert.False(cache.TryGet("kernel/v", out _));
            Assert.False(cache.TryGet("kernel/m", out _));
        }
        finally
        {
            Dispose(source);
        }
    }

    [Fact]
    public void EditingKeepsWhatThisVersionDoesNotUnderstand()
    {
        using var tmp = new TempDir();
        var p = WritePackageWithForeignContent(tmp);

        // Appending a set and compacting keep foreign sets, unreadable sets and unknown sections.
        TestHost.Packages.AddArtifacts(p, [Set(FakeArtifactDevice.Code(), ("kernel/new", [9]))], cancellationToken: TestContext.Current.CancellationToken);
        TestHost.Packages.Compact(p, cancellationToken: TestContext.Current.CancellationToken);
        var info = ModelPackage.Inspect(p);
        Assert.Equal(["cuda", "fake", "metal", "npu", "vulkan"], info.ArtifactSets.Select(s => s.Provider).Order());
        Assert.Equal(2, info.UnreadableArtifactSets.Count);
        var future = info.Sections.Single(s => s.Kind == FutureSectionKind.ToString(System.Globalization.CultureInfo.InvariantCulture));
        using (var fs = File.OpenRead(p))
        {
            var bytes = new byte[future.Length];
            fs.Seek(future.Offset, SeekOrigin.Begin);
            fs.ReadExactly(bytes);
            Assert.Equal(new byte[] { 7, 7, 7, 7 }, bytes);
        }

        // Converting copies the sets it can read.
        Assert.Equal(["cuda", "fake", "metal", "npu", "vulkan"], ModelPackage.ReadArtifactSets(p).Select(s => s.Descriptor[ArtifactDescriptorKeys.Provider]).Order());

        // Stripping selects readable sets by descriptor and unreadable ones by what their id names.
        Assert.Equal(2, TestHost.Packages.Strip(p, "vulkan", cancellationToken: TestContext.Current.CancellationToken));
        Assert.Equal(1, TestHost.Packages.Strip(p, "quantum", cancellationToken: TestContext.Current.CancellationToken));
        Assert.Equal(1, TestHost.Packages.Strip(p, "npu", "weights-layout", cancellationToken: TestContext.Current.CancellationToken));
        info = ModelPackage.Inspect(p);
        Assert.Equal(["cuda", "fake", "metal"], info.ArtifactSets.Select(s => s.Provider).Order());
        Assert.Empty(info.UnreadableArtifactSets);
        Assert.Equal("test_arch", info.Definition.Architecture);
    }
}
