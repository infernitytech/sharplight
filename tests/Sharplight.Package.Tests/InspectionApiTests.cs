using Sharplight.Graph;
using Sharplight.Runtime;
using Xunit;

namespace Sharplight.Package.Tests;

/// <summary>
/// The inspection API: dataflow edges for viewers, and the internal layout facts (header, section table, entry offsets) that stay out of
/// the public <see cref="PackageInfo"/> (#1131; Studio and <c>sharplight-convert info</c> read the section table themselves).
/// </summary>
public class InspectionApiTests
{
    [Fact]
    public void PublicInspectionTypesDescribeTheModelNotTheFileLayout()
    {
        Type[] types = [typeof(PackageInfo), typeof(ArtifactSetInfo), typeof(ArtifactEntryInfo), typeof(UnreadableArtifactSetInfo),
            typeof(PackageAttachmentInfo), typeof(PackageWeightInfo)];
        string[] layout = ["Offset", "Length", "HeaderLength", "SectionTableOffset", "SectionTableLength", "Sections"];
        foreach (var type in types)
        {
            var exposed = type.GetProperties(System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Instance).Select(p => p.Name).Intersect(layout);
            Assert.True(!exposed.Any() || type == typeof(PackageAttachmentInfo), $"{type.Name} exposes {string.Join(", ", exposed)}");
        }

        // An attachment's Length is its size (the bytes components read), not a section extent.
        Assert.Equal(["Length"], typeof(PackageAttachmentInfo).GetProperties().Select(p => p.Name).Intersect(layout));
        Assert.False(typeof(PackageSectionInfo).IsPublic);
        Assert.Null(typeof(ModelPackage).GetProperty(nameof(ModelPackage.SectionKinds)));
    }

    [Fact]
    public void SectionKindsListEveryKindOfTheFormat()
    {
        Assert.Equal(["DEFN", "WIDX", "WDAT", "ARTS", "DESC", "ATCH", "WLAY", "WACT", "WCBK", "BILD"], ModelPackage.SectionKinds);
    }

    [Fact]
    public void HeaderSectionsAndTableCoverTheFile()
    {
        using var tmp = new TempDir();
        var p = tmp.File("a.slm");
        var code = new ArtifactSet(FakeArtifactDevice.Code());
        code.Put("kernel/1", new byte[] { 1, 2, 3 });
        code.Put("kernel/2", new byte[40]);
        ModelPackage.Save(p, PackageTests.SmallDefinition(), [code], cancellationToken: TestContext.Current.CancellationToken);
        var info = ModelPackage.Inspect(p);

        Assert.Equal(64, info.HeaderLength);
        Assert.True(info.SectionTableOffset >= info.Sections.Max(s => s.Offset + s.Length));
        Assert.Equal(info.FileSize, info.SectionTableOffset + info.SectionTableLength);
        Assert.All(info.Sections, s => Assert.Contains(s.Kind, ModelPackage.SectionKinds));

        var set = Assert.Single(info.ArtifactSets);
        foreach (var entry in set.Entries)
        {
            Assert.InRange(entry.Offset, set.Offset, set.Offset + set.Length - entry.Size);
        }

        Assert.NotEqual(set.Entries[0].Offset, set.Entries[1].Offset);
    }

    [Fact]
    public void NodeInputsReferenceTheirProducers()
    {
        using var tmp = new TempDir();
        var p = tmp.File("a.slm");
        ModelPackage.Save(p, PackageTests.SmallDefinition(), [], cancellationToken: TestContext.Current.CancellationToken);
        var graph = ModelPackage.Inspect(p).Definition.Graphs.Single();
        var ids = graph.Nodes.Select(n => n.Id).ToHashSet();
        foreach (var node in graph.Nodes)
        {
            Assert.Equal(node.Inputs.Count, node.InputValues.Count);
            foreach (var input in node.InputValues)
            {
                if (input.Kind == ValueKind.Intermediate)
                {
                    Assert.Contains(input.Producer, ids);
                    Assert.True(input.Producer < node.Id || graph.Nodes.Select(n => n.Id).ToList().IndexOf(input.Producer) < graph.Nodes.ToList().IndexOf(node));
                }
                else
                {
                    Assert.Equal(-1, input.Producer);
                }
            }
        }

        Assert.Contains(graph.Nodes.SelectMany(n => n.InputValues), v => v.Kind == ValueKind.Weight);
        Assert.Contains(graph.Nodes.SelectMany(n => n.InputValues), v => v.Kind == ValueKind.Input);
    }
}
